"""Add jina retrieval prompts to ``swol-doge-embed`` requests.

jina-v5-text expects task prompts in the text itself; llama.cpp does not
add them and ignores ``input_type``. Clients opt in by sending
``input_type`` ``"query"`` or ``"document"`` (OpenViking does, via its
``query_param``/``document_param``). The field is always removed before
routing; requests without it pass through unchanged, so existing vectors
of other clients stay valid. Text that already starts with a prompt is
left alone.

Prompts are from jinaai/jina-embeddings-v5-text-small-retrieval:

https://huggingface.co/jinaai/jina-embeddings-v5-text-small-retrieval/blob/main/\
config_sentence_transformers.json

Tree
----
MODEL : str                     model group the hook applies to
PROMPTS : dict[str, str]        input_type -> prompt prefix
prefixed(text: str, prompt: str) -> str
add_prompts(data: dict) -> dict
EmbedPrefixHook(CustomLogger)
    async async_pre_call_hook(user_api_key_dict, cache, data: dict,
                              call_type: str) -> dict
handler : EmbedPrefixHook
"""

from litellm.integrations.custom_logger import CustomLogger

MODEL = "swol-doge-embed"
PROMPTS = {"query": "Query: ",
           "document": "Document: "}


def prefixed(text: str, prompt: str) -> str:
    """``prompt + text`` unless ``text`` already carries a prompt."""
    return text if text.startswith(("Query: ", "Document: ")) else prompt + text


def add_prompts(data: dict) -> dict:
    """Pop ``input_type`` and prefix string inputs (token ids untouched)."""
    data = dict(data)
    prompt = PROMPTS.get(data.pop("input_type", None))
    text = data.get("input")
    if prompt and isinstance(text, str):
        data["input"] = prefixed(text, prompt)
    elif prompt and isinstance(text, list):
        data["input"] = [prefixed(t, prompt) if isinstance(t, str) else t
                         for t in text]
    return data


class EmbedPrefixHook(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data,
                                  call_type):
        if "embedding" not in str(call_type) or data.get("model") != MODEL:
            return data
        return add_prompts(data)


handler = EmbedPrefixHook()

