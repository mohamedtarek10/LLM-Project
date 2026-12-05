# Changelog

One entry per working session, newest first. Each entry says what changed and
why. The commits are linked from `git log`.

## v1.0.0 (2026-12-05): reproducible from a clean clone

Fixes the review findings: the data, the image and CI must all work for
someone who is not on the author's machine.

### Data (DVC)
- The DVC remote moved from `D:/dvcstore`, a folder on one laptop, to the
  public GitHub repository
  [`LLM-Project-data`](https://github.com/mohamedtarek10/LLM-Project-data).
  `dvc pull` now works anonymously over HTTPS. `rag-publish-data` pushes;
  `rag-check-remote` refuses a machine-local default remote.
- `.gitattributes` forces LF endings, so DVC dependency hashes match on
  Windows and Linux and `dvc repro` does not re-run on CI for nothing.

### Docker
- The image builds from a clean clone. A `data` stage runs `dvc pull` for the
  corpus and index instead of copying a gitignored `faiss_ev/`.
- Added `docker-compose.yml`, `.env.example` and `scripts/compose_smoke.sh`.
- The service starts without `OPENAI_API_KEY`: `/health` reports the index
  and `llm_configured`, and `/ask` returns 503 saying what to set.

### Retrieval quality
- **Bug fix:** FAISS returns squared L2 distances, but LangChain scored them as
  plain L2. Most relevance scores went negative and threshold retrieval
  returned nothing for 16 of the 20 evaluation questions.
- The index is embedded with OpenAI `text-embedding-3-small` instead of the
  lexical hashing baseline.
- The RAGAS questions were rewritten so that the source PDF answers every
  one. Several old questions asked about topics the document never covers.
- RAGAS faithfulness went from 0.439 to **0.850** (threshold 0.75), with
  20 of 20 answers scored.

### CI
- New `compose` job: builds and probes the stack from a clean checkout.
- The RAGAS gate reports why it could not run (as a CI annotation, exit 2),
  as opposed to a low score (exit 1).
- Fixed a pasted API key with a trailing newline, which surfaced only as
  "Connection error".
- Fixed `pyarrow` 25+ requiring NumPy 2 while `langchain-community` caps it
  below 2.
- First merge of `DEV` into `main` through a pull request.

## 2026-10-25: CI pipeline

- GitHub Actions: lint, then test, then index rebuild, then the RAGAS
  faithfulness gate (< 0.75 fails the build), then the image push to GHCR.

## 2026-10-20: packaging, API, experiment tracking, data versioning

- Restructured into the installable `rag_service` package (`src/` layout,
  optional extras, console scripts `rag-extract`, `rag-ingest`, `rag-sweep`,
  `rag-eval`).
- FastAPI service: `POST /ask` returns `{answer, sources}`, and `GET /health`
  reports the document count. Empty questions are rejected with 422.
- MLflow: a chunking sweep logs one run per configuration and registers the
  best as `rag-chunking-best`.
- DVC: an `extract -> index` pipeline with `params.yaml`.

## 2026-01-21: prototype

- PDF reader, answer prompt, embedding creation and a Streamlit UI.
- Web scraping into the index and fine-tuning scaffolding.
