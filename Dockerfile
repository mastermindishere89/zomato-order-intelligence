FROM python:3.12-slim

WORKDIR /app

# dependencies first so this layer is cached when only code changes
# (requirements.txt starts with --extra-index-url for the CPU-only torch build)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY app/ app/
COPY guardrails/ guardrails/
COPY mlops/ mlops/
COPY models/ models/
COPY prompts/ prompts/
COPY data/ data/

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
