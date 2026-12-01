# pypdf is pure Python; only the installed package enters the runtime image.
FROM python:3.13-slim AS pdf-deps
RUN pip install --no-cache-dir --no-compile --no-deps --target=/pdf-deps pypdf==6.18.1

FROM ghcr.io/berriai/litellm:latest
COPY --from=pdf-deps /pdf-deps /opt/pdf-python
ENV PYTHONPATH=/opt/pdf-python

COPY pdf_text_hook.py embed_prefix_hook.py comfyui_provider.py /app/
COPY comfyui /app/comfyui
RUN python -c "from pypdf import PdfReader; from pdf_text_hook import handler; from embed_prefix_hook import handler; import comfyui_provider"
