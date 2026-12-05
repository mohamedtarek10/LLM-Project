"""Embedding backend selection, and serving an OpenAI-built index with no key.

The served index is built with OpenAI embeddings. The API must still start
without OPENAI_API_KEY (so `docker compose up` on a clean clone reports a
healthy index), and must say clearly why it cannot answer.
"""

import json

import pytest
from langchain_openai import OpenAIEmbeddings

from rag_service.config import PROJECT_ROOT, Settings
from rag_service.ingest.embeddings import HashingEmbeddings, MissingKeyEmbeddings, get_embeddings
from rag_service.ingest.pipeline import INDEX_META_FILE, build_index, load_index

FIXTURE_CORPUS = PROJECT_ROOT / "tests" / "fixtures" / "corpus.json"
OPENAI_MODEL = "text-embedding-3-small"


@pytest.fixture(autouse=True)
def no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_default_embedding_model_is_openai(monkeypatch):
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    assert Settings().embedding_model == OPENAI_MODEL


def test_params_yaml_builds_the_index_with_openai():
    from rag_service.cli import load_params

    assert load_params()["embedding"]["model"] == OPENAI_MODEL


def test_hashing_backend_needs_no_key():
    assert isinstance(get_embeddings(Settings(embedding_model="hashing")), HashingEmbeddings)


def test_openai_backend_with_a_key():
    embeddings = get_embeddings(Settings(embedding_model=OPENAI_MODEL, openai_api_key="sk-test"))
    assert isinstance(embeddings, OpenAIEmbeddings)
    assert embeddings.model == OPENAI_MODEL


def test_openai_backend_without_a_key_fails_by_default():
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_embeddings(Settings(embedding_model=OPENAI_MODEL))


def test_openai_backend_without_a_key_can_stand_in_for_loading():
    embeddings = get_embeddings(Settings(embedding_model=OPENAI_MODEL), require_key=False)
    assert isinstance(embeddings, MissingKeyEmbeddings)
    with pytest.raises(RuntimeError, match="needs OPENAI_API_KEY"):
        embeddings.embed_query("anything")
    with pytest.raises(RuntimeError, match="needs OPENAI_API_KEY"):
        embeddings.embed_documents(["anything"])


@pytest.fixture
def openai_index(tmp_path) -> Settings:
    """An index whose metadata says OpenAI built it.

    Built offline with hashing vectors, then relabelled: loading never embeds,
    so this exercises the keyless path exactly as the served image does.
    """
    settings = Settings(
        corpus_json=FIXTURE_CORPUS, index_dir=tmp_path / "index", embedding_model="hashing"
    )
    build_index(settings)
    meta_path = settings.index_dir / INDEX_META_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["embedding_model"] = OPENAI_MODEL
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return Settings(index_dir=settings.index_dir, embedding_model="hashing")


def test_openai_index_loads_without_a_key(openai_index):
    store = load_index(openai_index)
    assert store.index.ntotal > 0
    with pytest.raises(RuntimeError, match="needs OPENAI_API_KEY"):
        store.similarity_search("contract", k=1)


def test_engine_on_an_openai_index_is_healthy_but_cannot_answer_without_a_key(openai_index):
    from rag_service.rag import LLMNotConfiguredError
    from rag_service.rag.engine import RagEngine

    engine = RagEngine(openai_index)
    assert engine.documents_indexed > 0
    assert engine.llm_configured is False
    with pytest.raises(LLMNotConfiguredError):
        engine.ask("What is a contract?")


def test_ragas_questions_point_at_a_source_page():
    """Every gate question is grounded in a page of the 69-page source PDF."""
    records = json.loads(
        (PROJECT_ROOT / "data" / "ragas_questions.json").read_text(encoding="utf-8")
    )
    assert len(records) >= 20
    for record in records:
        assert record["question"].endswith("?")
        assert 1 <= record["source_page"] <= 69
