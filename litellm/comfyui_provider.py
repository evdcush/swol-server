"""ComfyUI image models for LiteLLM, taking turns with the chat model
on the GPUs.

A LiteLLM custom provider (``comfyui/<model>``) for
``/v1/images/generations`` and ``/v1/images/edits``, plus a pre-call hook
for chat requests. One image request at a time gets the GPUs: new chat
requests wait, running ones finish (llama.cpp's ``/slots`` show no work and
no chat request was let through for ``GRACE`` seconds), every model the
llama.cpp router (router mode) has loaded is unloaded, ComfyUI runs the
model's workflow, ComfyUI frees its models (``/free``; this waits until its
GPU memory is released), and the models that were loaded are loaded again.
Image requests queued behind one share its handover (no reload between
them). Chat requests for ``CHAT_MODELS`` wait during a handover and load
``CHAT_PRESET`` when the router has it unloaded (it does not load models by
itself), also when someone else unloaded it.

Workflows are ComfyUI API-format JSON in ``WORKFLOWS``; ``models.json``
there maps each model to its generate and edit workflow and to the node
inputs for prompt, seed, size and input images. LiteLLM must run one worker
process (its default): the handover state lives in this process.

Environment: ``COMFYUI_URL`` (http://comfyui:8188), ``LLAMA_CPP_CONTROL_URL``
(http://llama-cpp:8080), ``GPU_CHAT_PRESET`` (swol-doge),
``GPU_CHAT_MODELS`` (comma-separated LiteLLM model names served by the
router), ``COMFYUI_WORKFLOWS`` (/app/comfyui).

Tree
----
COMFYUI_URL, LLAMA_URL, CHAT_PRESET, WORKFLOWS : str
CHAT_MODELS : set[str]
GRACE, DRAIN_TIMEOUT, LOAD_TIMEOUT, RUN_TIMEOUT, FREE_BELOW : float / int
class Llama                              the llama.cpp router
    async status() -> dict[str, str]     model id -> loaded, unloaded, ...
    async load(model) / unload(model)    and wait for it
    async busy() -> bool                 a loaded model is generating
class ComfyUI
    async upload(name, data) -> str      input image name for LoadImage
    async run(workflow, output) -> list[bytes]   images of one prompt
    async free()                         unload models, wait for the VRAM
class Gpu                                the handover
    async chat_ready(model)              before a chat request
    gpu() -> async context manager       around an image request
read_file(file) -> bytes                 an uploaded image's bytes
workflow(spec, prompt, size, images, seed) -> dict
specs() -> dict                          models.json: model -> generate/edit
param(optional_params, name) -> object   size or n of the request
respond(model_response, images) -> ImageResponse
class ComfyUIImages(CustomLLM)
    async aimage_generation(model, prompt, model_response, ...)
        -> ImageResponse
    async aimage_edit(model, image, prompt, model_response, ...)
        -> ImageResponse
class GpuHook(CustomLogger)
    async async_pre_call_hook(user_api_key_dict, cache, data, call_type)
log : logging.Logger
GPU : Gpu
handler : ComfyUIImages                  custom_provider_map entry
hook : GpuHook                           callbacks entry
"""

import asyncio
import base64
import contextlib
import copy
import json
import logging
import os
import random
import time
import uuid

import httpx
from litellm import CustomLLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import ImageObject, ImageResponse

log = logging.getLogger(__name__)

COMFYUI_URL = os.environ.get('COMFYUI_URL', 'http://comfyui:8188').rstrip('/')
LLAMA_URL = os.environ.get('LLAMA_CPP_CONTROL_URL',
                           'http://llama-cpp:8080').rstrip('/')
CHAT_PRESET = os.environ.get('GPU_CHAT_PRESET', 'swol-doge')
CHAT_MODELS = set(os.environ.get(
    'GPU_CHAT_MODELS', 'swol-doge,muse-local,gpt-5.6-sol,gpt-5.6-sol-high,'
    'gpt-5.6-luna').split(','))
WORKFLOWS = os.environ.get('COMFYUI_WORKFLOWS', '/app/comfyui')
GRACE = 2.0  # s without a new chat request before the GPUs change hands
DRAIN_TIMEOUT = 600.0  # s to wait for running chat requests
LOAD_TIMEOUT = 900.0  # s for a llama.cpp model to load
RUN_TIMEOUT = 1800.0  # s for one ComfyUI prompt
FREE_BELOW = 1 << 30  # bytes torch may keep per GPU after /free


class Llama:
    """The llama.cpp server in router mode (``/models``, ``/slots``)."""

    def __init__(self, url=LLAMA_URL):
        self.url = url

    async def _get(self, path):
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.get(self.url + path)
            r.raise_for_status()
            return r.json()

    async def status(self) -> dict:
        data = (await self._get('/models'))['data']
        return {m['id']: (m.get('status') or {}).get('value', '')
                for m in data}

    async def _change(self, model, action, target):
        async with httpx.AsyncClient(timeout=30) as c:
            r = await c.post(f'{self.url}/models/{action}',
                             json={'model': model})
        if r.status_code >= 400 and not (action == 'unload'
                                         and 'not running' in r.text):
            raise RuntimeError(f'llama.cpp {action} {model}: {r.text}')
        deadline = time.monotonic() + LOAD_TIMEOUT
        while True:
            data = (await self._get('/models'))['data']
            state = next((m.get('status') or {} for m in data
                          if m['id'] == model), {})
            if state.get('value') == target:
                return
            if state.get('failed'):
                raise RuntimeError(f'llama.cpp could not {action} {model}')
            if time.monotonic() > deadline:
                raise TimeoutError(f'llama.cpp {action} {model} timed out')
            await asyncio.sleep(0.5)

    async def load(self, model):
        await self._change(model, 'load', 'loaded')

    async def unload(self, model):
        await self._change(model, 'unload', 'unloaded')

    async def busy(self) -> bool:
        for model, state in (await self.status()).items():
            if state == 'loaded':
                slots = await self._get(f'/slots?model={model}')
                if any(s.get('is_processing') for s in slots):
                    return True
        return False


class ComfyUI:
    """A ComfyUI server's HTTP API."""

    def __init__(self, url=COMFYUI_URL):
        self.url = url

    async def upload(self, name, data) -> str:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f'{self.url}/upload/image',
                             files={'image': (name, data)},
                             data={'overwrite': 'true'})
            r.raise_for_status()
        up = r.json()
        return f"{up['subfolder']}/{up['name']}" if up.get('subfolder') \
            else up['name']

    async def run(self, workflow, output) -> list:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(f'{self.url}/prompt', json={
                'prompt': workflow, 'client_id': str(uuid.uuid4())})
            if r.status_code >= 400:
                raise RuntimeError(f'ComfyUI rejected the workflow: {r.text}')
            prompt_id = r.json()['prompt_id']
            deadline = time.monotonic() + RUN_TIMEOUT
            try:
                while True:
                    r = await c.get(f'{self.url}/history/{prompt_id}')
                    entry = r.json().get(prompt_id)
                    if entry and (entry.get('status') or {}).get(
                            'completed') is not None:
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError('ComfyUI took too long')
                    await asyncio.sleep(1)
            except BaseException:
                with contextlib.suppress(Exception):
                    await c.post(f'{self.url}/queue',
                                 json={'delete': [prompt_id]})
                    await c.post(f'{self.url}/interrupt')
                raise
            status = entry.get('status') or {}
            if status.get('status_str') == 'error':
                errors = [m[1] for m in status.get('messages', [])
                          if m[0] == 'execution_error']
                raise RuntimeError('ComfyUI failed: ' + '; '.join(
                    str(e.get('exception_message', e)) for e in errors))
            images = []
            for image in entry['outputs'].get(output, {}).get('images', []):
                r = await c.get(f'{self.url}/view', params=image)
                r.raise_for_status()
                images.append(r.content)
        if not images:
            raise RuntimeError('ComfyUI returned no image')
        return images

    async def free(self):
        """Unload ComfyUI's models and wait until torch gave the GPU memory
        back (``/free`` only flags the worker), at most a minute."""
        async with httpx.AsyncClient(timeout=30) as c:
            await c.post(f'{self.url}/free', json={'unload_models': True,
                                                   'free_memory': True})
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                devices = (await c.get(f'{self.url}/system_stats')).json()[
                    'devices']
                if all(d.get('torch_vram_total', 0) <= FREE_BELOW
                       for d in devices if d.get('type') != 'cpu'):
                    return
                await asyncio.sleep(0.5)
        log.warning('ComfyUI still holds GPU memory after /free')


class Gpu:
    """Who has the GPUs: the chat model, or ComfyUI for an image."""

    def __init__(self, llama=None, comfy=None):
        self.llama, self.comfy = llama or Llama(), comfy or ComfyUI()
        self.images = asyncio.Lock()  # one image request at a time
        self.loading = asyncio.Lock()
        self.free = asyncio.Event()  # no handover: chat may run
        self.free.set()
        self.waiting = 0  # image requests queued for the GPUs
        self.admitting = 0  # chat requests between wait and admission
        self.admitted = 0.0  # when the last chat request was let through
        self.restore = None  # models to load again after the images

    async def chat_ready(self, model):
        """Wait out a handover, then make sure the chat model is loaded."""
        if model not in CHAT_MODELS:
            return
        await self.free.wait()
        self.admitting += 1  # counted from here on: a handover drains it
        try:
            async with self.loading:
                if (await self.llama.status()).get(CHAT_PRESET) != 'loaded':
                    await self.llama.load(CHAT_PRESET)
        finally:
            self.admitting -= 1
            self.admitted = time.monotonic()

    async def _take(self):
        self.free.clear()
        deadline = time.monotonic() + DRAIN_TIMEOUT
        while self.admitting or time.monotonic() - self.admitted < GRACE \
                or await self.llama.busy():
            if time.monotonic() > deadline:
                raise TimeoutError('the chat model stayed busy; no image')
            await asyncio.sleep(0.25)
        async with self.loading:
            self.restore = [m for m, s in (await self.llama.status()).items()
                            if s in ('loaded', 'loading')]
            for model in self.restore:
                await self.llama.unload(model)

    async def _give_back(self):
        try:
            await self.comfy.free()
            async with self.loading:
                for model in self.restore or []:
                    await self.llama.load(model)
        finally:
            self.restore = None
            self.free.set()

    @contextlib.asynccontextmanager
    async def gpu(self):
        """The GPUs for one image request; the first of a queue takes them
        from the chat model, the last gives them back."""
        self.waiting += 1
        try:
            await self.images.acquire()
        finally:
            self.waiting -= 1
        taken = False
        try:
            if self.restore is None:
                await self._take()
            taken = True
            yield
        finally:
            try:  # also when taking failed: the next one takes them anew
                if not self.waiting or not taken:
                    await self._give_back()
            finally:
                self.images.release()


GPU = Gpu()


async def read_file(file) -> bytes:
    """Bytes of one ``image`` of an edit request (bytes, a tuple
    ``(name, content, ...)`` or a file-like object)."""
    if isinstance(file, tuple):
        file = file[1]
    if isinstance(file, (bytes, bytearray)):
        return bytes(file)
    data = file.read()
    return await data if asyncio.iscoroutine(data) else data


def workflow(spec, prompt, size=None, images=(), seed=None) -> dict:
    """The model's workflow with prompt, seed, size and input images set;
    image slots without an image are removed with everything they feed."""
    with open(os.path.join(WORKFLOWS, spec['workflow'])) as f:
        wf = json.load(f)
    wf[spec['prompt'][0]]['inputs'][spec['prompt'][1]] = prompt
    node, key = spec['seed']
    wf[node]['inputs'][key] = random.randrange(2 ** 50) if seed is None \
        else seed
    if size and 'x' in str(size) and 'width' in spec:
        width, height = (int(v) for v in str(size).split('x'))
        wf[spec['width'][0]]['inputs'][spec['width'][1]] = width
        wf[spec['height'][0]]['inputs'][spec['height'][1]] = height
    for slot, name in zip(spec.get('images', []), images):
        wf[slot]['inputs']['image'] = name
    for slot in spec.get('images', [])[len(images):]:
        del wf[slot]
        for n in wf.values():
            for k in [k for k, v in n['inputs'].items()
                      if isinstance(v, list) and v and v[0] == slot]:
                del n['inputs'][k]
    return copy.deepcopy(wf)


def specs() -> dict:
    with open(os.path.join(WORKFLOWS, 'models.json')) as f:
        return json.load(f)


def param(optional_params, name):
    """``size`` or ``n`` of the request, as the hook passed it on."""
    return optional_params.get('comfyui_' + name,
                               optional_params.get(name))


def respond(model_response, images) -> ImageResponse:
    model_response.created = int(time.time())
    model_response.data = [ImageObject(b64_json=base64.b64encode(i).decode())
                           for i in images]
    return model_response


class ComfyUIImages(CustomLLM):
    """``comfyui/<model>``: the model's ComfyUI workflows (``models.json``)."""

    async def aimage_generation(self, model, prompt, model_response,
                                api_key, api_base, optional_params,
                                logging_obj, timeout=None, client=None):
        spec = specs()[model]['generate']
        images = []
        async with GPU.gpu():
            for _ in range(int(param(optional_params, 'n') or 1)):
                images += await GPU.comfy.run(workflow(
                    spec, prompt, param(optional_params, 'size')),
                    spec['output'])
        return respond(model_response, images)

    async def aimage_edit(self, model, image, prompt, model_response,
                          api_key, api_base, optional_params, logging_obj,
                          timeout=None, client=None):
        spec = specs()[model]['edit']
        files = image if isinstance(image, list) else [image]
        if len(files) > len(spec['images']):
            log.warning('%s edits %d of %d images', model,
                        len(spec['images']), len(files))
            files = files[:len(spec['images'])]
        names = [await GPU.comfy.upload(f'owu-{uuid.uuid4().hex}.png',
                                        await read_file(f)) for f in files]
        images = []
        async with GPU.gpu():
            for _ in range(int(param(optional_params, 'n') or 1)):
                images += await GPU.comfy.run(workflow(
                    spec, prompt or '', images=names), spec['output'])
        return respond(model_response, images)


class GpuHook(CustomLogger):
    """Chat requests wait for the GPUs and find their model loaded; image
    requests get ``size`` and ``n`` as ``comfyui_size`` and ``comfyui_n``
    (LiteLLM passes on only such unknown keys to a custom provider)."""

    async def async_pre_call_hook(self, user_api_key_dict, cache, data,
                                  call_type):
        if data.get('model') in specs():
            for name in ('size', 'n'):
                if data.get(name) is not None:
                    data['comfyui_' + name] = data[name]
        await GPU.chat_ready(data.get('model'))
        return data


handler = ComfyUIImages()
hook = GpuHook()

