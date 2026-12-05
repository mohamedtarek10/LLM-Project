# syntax=docker/dockerfile:1
#
# Builds from a clean clone: the corpus and the FAISS index are not in the
# build context (they are DVC outputs, gitignored and dockerignored). The
# `data` stage pulls them from the public DVC remote on GitHub, which needs no
# credentials, at exactly the versions recorded in dvc.lock.

# --- data: fetch the versioned corpus and index ----------------------------- #
FROM python:3.11-slim AS data

ENV PIP_NO_CACHE_DIR=1
RUN pip install "dvc>=3.55,<4"

WORKDIR /repo
COPY .dvc/config .dvc/config
COPY dvc.yaml dvc.lock params.yaml ./
# No .git in the context, so tell DVC not to look for one.
RUN dvc config core.no_scm true \
    && dvc pull data/corpus.json faiss_ev \
    && test -s faiss_ev/index.faiss \
    && test -s faiss_ev/index_meta.json

# --- runtime ---------------------------------------------------------------- #
FROM python:3.11-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, cached independently of the source.
COPY pyproject.toml README.md ./
COPY src/rag_service/__init__.py src/rag_service/__init__.py
RUN pip install --upgrade pip && pip install -e .

COPY src/ src/
COPY data/eval_questions.json data/ragas_questions.json data/
COPY --from=data /repo/data/corpus.json data/corpus.json
COPY --from=data /repo/faiss_ev/ faiss_ev/

RUN useradd --create-home --uid 10001 app
USER app

ENV RAG_INDEX_DIR=/app/faiss_ev \
    RAG_CORPUS_JSON=/app/data/corpus.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import json,sys,urllib.request; \
d=json.load(urllib.request.urlopen('http://localhost:8000/health')); \
sys.exit(0 if d['status']=='healthy' and d['documents_indexed']>0 else 1)"

CMD ["uvicorn", "rag_service.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
