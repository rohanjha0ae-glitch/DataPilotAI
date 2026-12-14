from types import SimpleNamespace
import pandas as pd
import pytest

from src.profiler import profile_dataset
from src import ai_engine


class _FakeModels:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return SimpleNamespace(text=next_item)


def _install_fake_client(monkeypatch, responses):
    fake_models = _FakeModels(responses)

    class _FakeClient:
        def __init__(self, api_key):
            self.api_key = api_key
            self.models = fake_models

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test")
    monkeypatch.setattr(ai_engine.genai, "Client", _FakeClient)
    return fake_models


def test_analyze_dataset_rejects_empty_df():
    df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty dataset"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")


def test_analyze_dataset_rejects_blank_question():
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="enter a question"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "   ")


def test_analyze_dataset_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    df = pd.DataFrame({"a": [1, 2]})
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")


def test_analyze_dataset_with_verification_verified_and_unsupported(monkeypatch):
    df = pd.DataFrame({"product": ["Laptop", "Mouse", "Laptop"]})
    profile = profile_dataset(df)

    _install_fake_client(monkeypatch, [
        "The dataset has 3 rows.",
        "The dataset has 10 rows.",
    ])

    verified = ai_engine.analyze_dataset_with_verification(
        df=df,
        profile=profile,
        question="How many rows are in the dataset?",
    )
    assert verified["verification"]["status"] == "verified"

    unsupported = ai_engine.analyze_dataset_with_verification(
        df=df,
        profile=profile,
        question="How many rows are in the dataset?",
    )
    assert unsupported["verification"]["status"] == "unsupported"


def test_generate_quality_recommendations_returns_markdown(monkeypatch):
    df = pd.DataFrame({"product": ["Laptop", None], "price": [55000, 500]})
    profile = profile_dataset(df)
    fake_models = _install_fake_client(
        monkeypatch,
        ["## Observed Data-Quality Findings\n- 1 missing cell in product."],
    )

    result = ai_engine.generate_quality_recommendations(df=df, profile=profile)
    assert "Observed Data-Quality Findings" in result
    assert len(fake_models.calls) == 1
    assert "verified_statistics" in fake_models.calls[0]["contents"]


def test_empty_gemini_response_raises_runtime_error(monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    _install_fake_client(monkeypatch, [""])

    with pytest.raises(RuntimeError, match="empty response"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")


def test_rate_limit_retries_and_recovers(monkeypatch):
    from google.genai import errors as genai_errors

    df = pd.DataFrame({"a": [1, 2]})
    rate_limit_err = genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
    fake_models = _install_fake_client(monkeypatch, [rate_limit_err, "Recovered answer."])
    monkeypatch.setattr(ai_engine.time, "sleep", lambda _: None)

    result = ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")
    assert result == "Recovered answer."
    assert len(fake_models.calls) == 2


def test_rate_limit_exhaustion_raises_friendly_error(monkeypatch):
    from google.genai import errors as genai_errors

    df = pd.DataFrame({"a": [1, 2]})
    errors_seq = [
        genai_errors.APIError(429, {"error": {"message": "Rate limit"}}),
        genai_errors.APIError(429, {"error": {"message": "Rate limit"}}),
        genai_errors.APIError(429, {"error": {"message": "Rate limit"}}),
    ]
    _install_fake_client(monkeypatch, errors_seq)
    monkeypatch.setattr(ai_engine.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="rate limit or quota exceeded"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")


def test_service_unavailable_exhaustion_raises_friendly_error(monkeypatch):
    from google.genai import errors as genai_errors

    df = pd.DataFrame({"a": [1, 2]})
    errors_seq = [
        genai_errors.APIError(503, {"error": {"message": "Busy"}}),
        genai_errors.APIError(503, {"error": {"message": "Busy"}}),
        genai_errors.APIError(503, {"error": {"message": "Busy"}}),
    ]
    _install_fake_client(monkeypatch, errors_seq)
    monkeypatch.setattr(ai_engine.time, "sleep", lambda _: None)

    with pytest.raises(RuntimeError, match="temporarily busy"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")


def test_non_retryable_api_error_fails_immediately(monkeypatch):
    from google.genai import errors as genai_errors

    df = pd.DataFrame({"a": [1, 2]})
    bad_request = genai_errors.APIError(400, {"error": {"message": "Bad request"}})
    fake_models = _install_fake_client(monkeypatch, [bad_request])

    with pytest.raises(RuntimeError, match="Gemini API error"):
        ai_engine.analyze_dataset(df, profile_dataset(df), "How many rows?")
    assert len(fake_models.calls) == 1
