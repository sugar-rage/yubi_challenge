FROM python:3.14.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.lock ./
RUN python -m pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r requirements.lock \
    && mkdir -p /app/outputs

COPY config/ ./config/
COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md README_STAGE1.md SUBMISSION.md ./

RUN python -m compileall -q src tests

CMD ["python", "-m", "src.main", "--seed", "42", "--output-dir", "/app/outputs"]
