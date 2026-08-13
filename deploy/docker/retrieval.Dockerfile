# Retrieval microservice (Session 4/5)
#
# Multi-stage build: install dependencies in a build stage so pip's cache
# and build tools don't end up in the final image. The vector store and
# corpus are baked into the image here for simplicity -- this is a
# deliberate simplification for a learning project. A production system
# would more likely pull the index from object storage or a volume at
# startup, so re-indexing doesn't require a new image build.

FROM python:3.12-slim AS builder

WORKDIR /build
COPY retrieval/requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

FROM python:3.12-slim

# Run as a non-root user -- no reason this process needs root.
RUN useradd --create-home --uid 1000 appuser
WORKDIR /app

COPY --from=builder /root/.local /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH \
    PYTHONUNBUFFERED=1

COPY retrieval/query.py retrieval/service.py ./
COPY data/vector_store.pkl /data/vector_store.pkl

RUN mkdir -p /data && chown -R appuser:appuser /app /data
USER appuser

EXPOSE 8000
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8000"]
