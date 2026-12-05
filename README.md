# LLM-Project — RAG Q&A Service

[![CI](https://github.com/mohamedtarek10/LLM-Project/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/mohamedtarek10/LLM-Project/actions/workflows/ci.yml)

Retrieval-augmented question answering over a structured document corpus.
Answers cite their sources as **article citations**, not chunk ids.

[Architecture](#architecture) · [Changelog](CHANGELOG.md) ·
RAGAS faithfulness **0.850** (gate: 0.75)

## Quick start (3 commands)

Needs only Docker and Git. No `dvc` install and no credentials.

```bash
git clone https://github.com/mohamedtarek10/LLM-Project.git && cd LLM-Project
cp .env.example .env        # optional: put OPENAI_API_KEY in it to enable /ask
docker compose up --build
```

The image builds from a clean clone. Its first stage runs `dvc pull` against
the [public DVC remote](#where-the-data-lives-a-github-repository-as-the-dvc-remote)
and fetches the corpus and FAISS index at the exact versions in `dvc.lock`.
They are then baked into the image, so the running container downloads
nothing and builds no index.

Without `OPENAI_API_KEY` the API still starts: `/health` reports the index
with `"llm_configured": false`, and `/ask` returns 503 with a message saying
what to set. With the key, questions are embedded with the same model that
built the index (`text-embedding-3-small`, recorded in
`faiss_ev/index_meta.json`) and answered by `gpt-4o-mini`.

To check the whole stack end to end (build, health, 422 on a blank question,
and 503 or 200 on a real one):

```bash
scripts/compose_smoke.sh
```

## Architecture

```mermaid
flowchart LR
    subgraph data["Data pipeline (DVC: dvc.yaml, params.yaml)"]
        PDF["files/*.pdf"] -->|rag-extract| CORPUS["data/corpus.json"]
        CORPUS -->|"rag-ingest<br/>text-embedding-3-small"| INDEX["faiss_ev/<br/>FAISS index"]
    end
    REMOTE[("LLM-Project-data<br/>public GitHub DVC remote")]
    INDEX -->|rag-publish-data| REMOTE
    REMOTE -->|"dvc pull (anonymous HTTPS)"| IMAGE

    subgraph svc["docker compose"]
        IMAGE["Docker image<br/>data stage: dvc pull"] --> API["FastAPI<br/>POST /ask · GET /health"]
        API --> ENGINE["RagEngine<br/>history-aware retrieval"]
        ENGINE --> RETRIEVER["FAISS retriever<br/>k=4, relevance threshold"]
        ENGINE --> LLM["OpenAI gpt-4o-mini"]
    end
    CLIENT(["Client / Streamlit UI"]) -->|question| API
    API -->|"answer + cited sources"| CLIENT

    subgraph ci["GitHub Actions (every push and pull request)"]
        LINT[lint] --> TEST[test]
        TEST --> COMPOSE["compose smoke test<br/>clean build"]
        TEST --> IDX["index: dvc pull + repro"]
        IDX --> GATE{"RAGAS faithfulness<br/>>= 0.75?"}
        GATE -->|yes| GHCR["push image to GHCR"]
        COMPOSE --> GHCR
    end

    SWEEP["rag-sweep<br/>chunking experiments"] --> MLFLOW[("MLflow<br/>registry: rag-chunking-best")]
```

| Part | Where | What it does |
| ---- | ----- | ------------ |
| Extraction | `src/rag_service/extraction/` | PDF to one JSON record per article (Arabic and English headings) |
| Ingestion | `src/rag_service/ingest/` | chunking, embeddings, FAISS index, article citations |
| RAG engine | `src/rag_service/rag/` | history-aware retriever plus the answer chain; one instance per process |
| API | `src/rag_service/api/` | FastAPI contract: 422 for invalid input, 503 without an engine or key |
| Evaluation | `src/rag_service/evaluation/` | retrieval metrics for the sweep; the RAGAS faithfulness gate |
| Tracking | `src/rag_service/tracking/` | MLflow sweep and model registry |
| Data remote | `src/rag_service/data_remote.py` | publishing to, and checking, the GitHub DVC remote |

## Run it

Check it is up:

```bash
curl -s localhost:8000/health
```

### Ask a question

```bash
curl -s localhost:8000/ask -H 'content-type: application/json' -d '{"question": "What are the obligations of the seller?"}'
```

```json
{
  "answer": "...",
  "sources": ["Article 418", "Article 419 (repealed)"]
}
```

Interactive docs: <http://localhost:8000/docs>

## API

| Method | Path      | Request                                      | Response |
| ------ | --------- | -------------------------------------------- | -------- |
| `GET`  | `/health` | –                                            | `{"status": "healthy", "documents_indexed": 1234}` |
| `POST` | `/ask`    | `{"question": str, "session_id": str?}`      | `{"answer": str, "sources": [str]}` |

An empty or whitespace-only `question` is rejected with **422** before the
model is called (see `tests/test_api.py`).

## Local development

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev,ingest,ui,tracking]"
pytest
```

Run the API locally:

```bash
uvicorn rag_service.api.app:app --reload --port 8000
```

Run the Streamlit UI (same engine, same citations):

```bash
streamlit run streamlit_app.py
```

## Data versioning (DVC)

The source PDF and the derived article JSON are both tracked with DVC, so the
repository holds pointers and the storage remote holds the bytes.

```bash
dvc pull      # fetch the tracked PDF, the derived corpus JSON and the index
dvc repro     # rebuild the JSON from the PDF, then re-index the corpus
dvc metrics show
```

Two stages, defined in `dvc.yaml`:

| Stage | Command | In | Out |
| ----- | ------- | -- | --- |
| `extract` | `rag-extract` | `files/*.pdf` | `data/corpus.json` |
| `index`   | `rag-ingest`  | `data/corpus.json` | `faiss_ev/` |

`dvc repro` re-runs a stage only when its dependencies or its `params.yaml`
entries change, so changing `chunking.chunk_size` re-indexes without re-parsing
the PDF.

### Where the data lives: a GitHub repository as the DVC remote

The DVC remote is a second public repository,
[`LLM-Project-data`](https://github.com/mohamedtarek10/LLM-Project-data).
`.dvc/config` defines two remotes over the same storage:

| Remote | URL | Used for | Needs |
| ------ | --- | -------- | ----- |
| `github` (default) | `https://raw.githubusercontent.com/mohamedtarek10/LLM-Project-data/main/dvcstore` | `dvc pull` | nothing: anonymous HTTPS |
| `github-push` | `../../LLM-Project-data/dvcstore` (a clone next to this repo) | `dvc push` | write access to the data repo |

**Why GitHub and not S3, Google Drive or DagsHub?**

- **Anyone can pull, with no account and no secret.** DVC stores data as plain
  content-addressed files (`files/md5/ab/cdef…`). GitHub serves every file of a
  public repository over HTTPS, and DVC's `http` remote reads exactly that
  layout. A reviewer, a CI runner and the Docker build all run `dvc pull` the
  same way.
- **No new service to sign up for or pay for.** The first remote was
  `D:/dvcstore`, a folder on one laptop that nobody else could reach. DagsHub
  had closed registration. Google Drive now blocks DVC's default sign-in app
  and makes every reader log in. Cloud buckets need a billing account.
- **The data is small.** The PDF is 4.5 MB, and the corpus and FAISS index
  together are under 1 MB. That is well inside GitHub's 100 MB per-file limit.
  The data repo carries `* -text` in `.gitattributes`, so Git never rewrites
  line endings inside DVC objects and every hash stays valid.
- **The data keeps its own history.** Code and data are versioned apart, so a
  data change is a commit in the data repo and a new `dvc.lock` here.

Trade-offs: the HTTPS remote is read-only, so publishing takes two steps (a
`dvc push` into the clone, then a `git push`), and the approach does not scale
to gigabytes. For a large corpus, move `github` to an S3 bucket.
`rag-check-remote` (also run in CI and the tests) refuses a default remote
that is a machine-local path or not anonymous HTTPS, so the `D:/` mistake
cannot come back.

**Pull (anyone):**

```bash
dvc pull            # PDF, corpus JSON and FAISS index, no credentials
dvc status          # "Data and pipelines are up to date."
```

**Publish (maintainer):**

```bash
git clone https://github.com/mohamedtarek10/LLM-Project-data.git ../LLM-Project-data
dvc repro                                  # rebuild what changed
rag-publish-data -m "Describe the data change"   # dvc push -r github-push + git push
git add dvc.lock files/*.dvc && git commit -m "Update data"
```

### The corpus format

`rag-extract` segments the PDF into one record per article, finding both
Arabic (`مادة 12`, `المادة ١٢`) and English (`Article 12`) headings:

```json
[
  {"article_number": 418, "text": "...", "repealed": false, "source_pages": [92]}
]
```

Article numbers are normalised to integers (Arabic-Indic digits included) and a
non-numeric heading is rejected rather than entering the corpus as a string.
Articles whose body carries a repeal marker (`ملغاة`, `repealed`) are flagged,
and the flag shows up in the citation as `Article 418 (repealed)`.

## Experiment tracking (MLflow)

```bash
rag-sweep --chunk-sizes 500 1000 2000 --overlaps 100 400
mlflow ui --backend-store-uri sqlite:///mlflow.db   # http://localhost:5000
```

Each configuration is one MLflow run, logging `chunk_size`, `overlap`,
`embedding_model`, `retriever_k` and `score_threshold` as params, and retrieval
quality as metrics:

| Metric | Meaning |
| ------ | ------- |
| `hit_rate_at_k`  | share of questions whose expected source is in the top k |
| `recall_at_k`    | share of expected sources retrieved, per question |
| `mrr_at_k`       | 1 / rank of the first correct source |
| `precision_at_k` | share of retrieved chunks that were expected |

Runs are ranked on `hit_rate`, with `mrr` breaking ties, and the winner is
registered in the MLflow Model Registry as **`rag-chunking-best`**. The
registered artifact carries the FAISS index that config produced, so the
registered version retrieves exactly as the sweep measured.

Comparison screenshots live in [`reports/`](reports/).

### Embedding backends

The sweep scores *retrieval*, not generation, so it never calls an LLM. The
`embedding_model` setting selects the backend:

| Value | Backend |
| ----- | ------- |
| `text-embedding-3-small` | OpenAI. The served index and the `params.yaml` default |
| `hashing` | deterministic hashed bag-of-words. Offline, no key; used by the unit tests |
| `hf:<model-id>` | local sentence-transformers |

`hashing` is a lexical baseline, not a semantic model. It is useful for
comparing chunking mechanics offline:

```bash
rag-sweep --embedding-models hashing                  # no key, free
rag-sweep --embedding-models text-embedding-3-small   # production quality
```

### The evaluation set

`data/eval_questions.json` pairs each question with the citation that should
come back. If it is absent, the sweep derives one from the corpus by taking a
distinctive sentence out of each record and asking which record it came from —
a real retrieval test that needs no LLM, so it can gate CI.

## CI

`.github/workflows/ci.yml` runs on every push to `DEV` and `main` and on every
pull request. Each job gates the ones after it.

| Job | Does | Needs a secret |
| --- | ---- | -------------- |
| `lint` | `ruff check` and `ruff format --check` | no |
| `test` | the pytest suite (offline `hashing` embeddings), uploading a JUnit report | no |
| `compose` | builds the image from the clean checkout, then probes `/health`, a 422 and `/ask` | no |
| `index` | `dvc pull && dvc repro`, then checks the index answers a query | `OPENAI_API_KEY` |
| `faithfulness` | **fails the build if RAGAS faithfulness < 0.75** | `OPENAI_API_KEY` |
| `image` | on pushes only: builds and pushes to GHCR, then smoke-tests the pushed image | no (uses `GITHUB_TOKEN`) |

### The faithfulness gate

`rag-eval` asks the live pipeline the 20 questions in
`data/ragas_questions.json`, then scores each answer with RAGAS faithfulness —
is every claim in the answer supported by the passages actually retrieved? The
command exits non-zero when the mean falls below the threshold, which is what
fails the job:

```bash
rag-eval --questions data/ragas_questions.json --min-faithfulness 0.75
```

Every question in `data/ragas_questions.json` records the page of the source
PDF that answers it. A question the document cannot answer measures the
question set, not the pipeline. Measured for v1.0.0: faithfulness **0.850**,
20 of 20 answers scored (`gpt-4o-mini` as both answerer and judge). Every CI
run re-measures it, and the report is uploaded as the `ragas-report`
artifact.

`rag-eval` exits 0 when the gate passes, 1 when faithfulness is below the
threshold, and 2 when the evaluation could not run at all (for example a bad
key). In the last case the cause appears as an annotation on the run page.

Two deliberate choices:

- A question that retrieved nothing gets **no score** rather than a zero.
  Scoring an honest "not in the documents" reply as unfaithful would push the
  pipeline toward confident guessing, which is the failure the gate exists to
  catch.
- If **nothing** could be scored the gate **fails**. An empty result must never
  pass by vacuous truth.

RAGAS judges answers with an LLM, so this job needs `OPENAI_API_KEY` under
*Settings → Secrets and variables → Actions*. Without it the job fails with an
explicit message rather than passing silently. It is skipped for pull requests
from forks, which cannot read secrets.

### Data in CI

The `index` job runs `rag-check-remote`, then `dvc pull && dvc repro` from
the public GitHub remote. Pulling needs no secret. `dvc repro` re-embeds only
when the data, code or `params.yaml` changed since `dvc.lock`, and that step
uses `OPENAI_API_KEY`. Only if GitHub cannot be reached does the job fall back
to `tests/fixtures/corpus.json`, a 12-article fixture indexed offline with
`hashing`. It says so in the job log.

## Tests in Docker

`Dockerfile.test` builds an image with the full toolchain (the `dev`,
`ingest` and `tracking` extras, plus `git` and `dvc`). Run every test in it,
including the DVC round trip that publishes to a Git data repo and pulls it
back over HTTP:

```bash
docker build -f Dockerfile.test -t rag-service-test .
docker run --rm rag-service-test
# also check that the live GitHub remote serves the tracked PDF:
docker run --rm -e RAG_LIVE_DVC=1 rag-service-test pytest -q tests/test_data_remote.py
```

## Layout

```
src/rag_service/
  config.py            # every tunable knob; `as_run_params()` feeds MLflow
  extraction/          # PDF -> text (optional OCR)
  ingest/              # corpus -> chunks -> embeddings -> FAISS; citations
  rag/                 # prompts + the engine (retriever, LLM, chain)
  api/                 # FastAPI app, schemas, dependencies
  evaluation/          # retrieval metrics + the RAGAS faithfulness gate
  tracking/            # the MLflow sweep and registered model
  cli.py               # rag-extract / rag-ingest / rag-sweep / rag-eval
tests/                 # API contract, citations, ingestion, gate logic
  fixtures/corpus.json # 12-article corpus CI builds from
reports/               # MLflow / Locust / RAGAS artifacts
.github/workflows/     # lint -> test -> index -> faithfulness -> image
```

## Configuration

Every setting is overridable by environment variable with the `RAG_` prefix
(`RAG_CHUNK_SIZE`, `RAG_EMBEDDING_MODEL`, `RAG_INDEX_DIR`, ...). See
`src/rag_service/config.py`.

## Fine-tuning (optional, separate from serving)

```bash
pip install -e ".[finetune]"
python -m finetune.trainer --model_name <hf-model-id> --data_path <dataset.json>
```
