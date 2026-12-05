"""Relevance scores and threshold retrieval over a real FAISS index.

Regression: LangChain scored FAISS's squared L2 distances as if they were
plain L2, so most scores went negative and `similarity_score_threshold`
retrieval returned nothing. In CI that left 16 of 20 RAGAS questions with no
context, and faithfulness fell to 0.484.
"""

import json
import warnings
from pathlib import Path

import pytest

from rag_service.config import PROJECT_ROOT, Settings
from rag_service.ingest.pipeline import build_index, load_index, squared_l2_relevance

FIXTURE_CORPUS = PROJECT_ROOT / "tests" / "fixtures" / "corpus.json"


@pytest.mark.parametrize(
    "distance,expected",
    [(0.0, 1.0), (1.0, 0.75), (2.0, 0.5), (4.0, 0.0), (4.5, 0.0), (-0.1, 1.0)],
)
def test_squared_l2_relevance_maps_unit_vector_distances_onto_0_1(distance, expected):
    assert squared_l2_relevance(distance) == pytest.approx(expected)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        corpus_json=FIXTURE_CORPUS,
        index_dir=tmp_path / "index",
        embedding_model="hashing",
        openai_api_key=None,
    )


@pytest.fixture
def fixture_questions() -> list[str]:
    """One question per fixture article, phrased from its own words."""
    records = json.loads(Path(FIXTURE_CORPUS).read_text(encoding="utf-8"))
    return [" ".join(record["text"].split()[:8]) for record in records]


def threshold_retriever(store, settings):
    return store.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"k": settings.retriever_k, "score_threshold": settings.score_threshold},
    )


@pytest.mark.parametrize("loaded", [False, True], ids=["built", "loaded"])
def test_relevance_scores_stay_within_0_1(settings, fixture_questions, loaded):
    store = build_index(settings)
    if loaded:
        store = load_index(settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # LangChain warns on out-of-range scores
        for question in fixture_questions:
            for _, score in store.similarity_search_with_relevance_scores(question, k=4):
                assert 0.0 <= score <= 1.0


def test_threshold_retrieval_finds_context_for_every_question(settings, fixture_questions):
    build_index(settings)
    retriever = threshold_retriever(load_index(settings), settings)
    empty = [q for q in fixture_questions if not retriever.invoke(q)]
    assert empty == []


def test_unrelated_text_still_ranks_below_a_near_duplicate(settings, fixture_questions):
    store = build_index(settings)
    question = fixture_questions[0]
    scores = [score for _, score in store.similarity_search_with_relevance_scores(question, k=4)]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] > 0.6
