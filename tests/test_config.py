"""Settings: how the OpenAI key is read."""

import pytest

from rag_service.config import Settings


@pytest.mark.parametrize("raw", ["sk-abc\n", "  sk-abc  ", "sk-abc\r\n", "\tsk-abc\n "])
def test_api_key_from_the_environment_is_stripped(monkeypatch, raw):
    """Regression: a pasted CI secret with a trailing newline made every
    OpenAI call fail with an opaque 'Connection error'."""
    monkeypatch.setenv("OPENAI_API_KEY", raw)
    assert Settings().openai_api_key == "sk-abc"


def test_explicit_api_key_is_stripped_too():
    assert Settings(openai_api_key=" sk-abc\n").openai_api_key == "sk-abc"


@pytest.mark.parametrize("raw", ["", "   ", "\n"])
def test_blank_api_key_means_no_key(monkeypatch, raw):
    monkeypatch.setenv("OPENAI_API_KEY", raw)
    assert Settings().openai_api_key is None


def test_missing_api_key_is_none(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert Settings().openai_api_key is None
