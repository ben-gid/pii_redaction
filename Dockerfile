FROM python:3.14-slim

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set working directory
WORKDIR /app

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Sync API deps - no torch yet
RUN uv sync --frozen --only-group docker --no-install-project

# Install CPU torch directly, overriding any CUDA version.
# Pinned: torch 2.16 removed torch.jit.script, which transformers' DeBERTa code uses.
RUN uv pip install torch==2.15.0 \
    --index-url https://download.pytorch.org/whl/cpu \
    --reinstall

# Bake the model in: downloading it at startup slows every cold start, and
# Cloud Run's filesystem is RAM, so it would also eat into the memory limit.
ENV MODEL_ID=bengid/pii-redaction-deberta-small
RUN uv run --no-sync python -c "import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ['MODEL_ID'])"
ENV HF_HUB_OFFLINE=1

# copy pii redactor and api to workdir
COPY pii_redaction/ pii_redaction/
COPY api/ api/                   

# Set environment variables
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

# add --no-sync so uv doesn't install default project dependencies
CMD ["uv", "run", "--no-sync", "python", "-m", "api.app.main"]