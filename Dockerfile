# Agent image: runs the end-to-end demo (scripts/demo.py) against a ledger. The LLM is NOT in the image:
# OLLAMA_URL points at Ollama (on the host by default, see 0-dev-platform/demo).
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY gateway.toml ./
COPY scripts ./scripts
ENV AGENT_GATEWAY_CONFIG=/app/gateway.toml PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
USER nobody
CMD ["python", "scripts/demo.py", "--yes"]
