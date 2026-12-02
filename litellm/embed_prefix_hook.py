"""Add embedding model retrieval prompts to ``swol-doge-embed`` requests.

Most embed models expect task prompts in the text itself; llama.cpp does not
add them and ignores ``input_type``. Clients opt in by sending
``input_type`` ``"query"`` or ``"document"`` (OpenViking does, via its
``query_param``/``document_param``). The field is always removed before
routing; requests without it pass through unchanged, so existing vectors
of other clients stay valid. Text that already starts with a prompt is
left alone.

Model retrieval prefixes are referenced from their
``config_sentence_transformers.json`` file, found in the model repo in HF.


+------------------+-----------------------------------+--------------------------+
|       MODEL      |               QUERY               |         DOCUMENT         |
+==================+===================================+==========================+
| embeddinggemma-2 | ``task: search result | query: `` | ``title: none | text: `` |
+------------------+-----------------------------------+--------------------------+
| jina-v5-text     | ``Query: ``                       | ``Document: ``           |
+------------------+-----------------------------------+--------------------------+
| foo              |                                   |                          |
+------------------+-----------------------------------+--------------------------+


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

# jina-v5-text (small: 1024, nano: 768)
#PROMPTS = {"query": "Query: ",
#           "document": "Document: "}
# embeddinggemma-2 (768)
PROMPTS = {"query": "task: search result | query: ",
           "document": "title: none | text: "}


def prefixed(text: str, prompt: str) -> str:
    """``prompt + text`` unless ``text`` already carries a prompt."""
    prompt_text = text
    if not text.startswith((PROMPTS['query'], PROMPTS['document'])):
        prompt_text = prompt + text
    return prompt_text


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
    async def async_pre_call_hook(
        self,
        user_api_key_dict,
        cache,
        data,
        call_type
    ):
        if "embedding" not in str(call_type) or data.get("model") != MODEL:
            return data
        return add_prompts(data)


handler = EmbedPrefixHook()
