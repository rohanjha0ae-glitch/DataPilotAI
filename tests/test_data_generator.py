import json
from types import SimpleNamespace

import pandas as pd
import pytest

from src import data_generator
from src.data_generator import (
    check_duplicate_questions,
    deduplicate_examples,
    generate_training_data,
    parse_and_filter_examples,
)
from src.profiler import profile_dataset
from src.schemas import TrainingDataset, TrainingExample


def test_duplicate_questions_are_rejected():
    dataset = TrainingDataset(
        examples=[
            {
                "question": "How many rows are missing?",
                "answer": "There are 5.",
                "category": "data_quality",
                "difficulty": "beginner"
            },
            {
                "question": "How many rows are missing?",
                "answer": "There are 5.",
                "category": "data_quality",
                "difficulty": "beginner"
            }
        ]
    )

    with pytest.raises(ValueError, match="Duplicate question"):
        check_duplicate_questions(dataset)


def test_similar_questions_are_rejected():
    dataset = TrainingDataset(
        examples=[
            {
                "question": "How many rows contain missing values?",
                "answer": "There are 5.",
                "category": "data_quality",
                "difficulty": "beginner"
            },
            {
                "question": "How many rows contain missing value?",
                "answer": "There are 5.",
                "category": "data_quality",
                "difficulty": "beginner"
            }
        ]
    )

    with pytest.raises(ValueError, match="similar questions"):
        check_duplicate_questions(dataset)


def test_distinct_questions_are_accepted():
    dataset = TrainingDataset(
        examples=[
            {
                "question": "How many rows are in the dataset?",
                "answer": "There are 100.",
                "category": "data_summary",
                "difficulty": "beginner"
            },
            {
                "question": "Which column has the most missing values?",
                "answer": "Column age.",
                "category": "data_quality",
                "difficulty": "intermediate"
            }
        ]
    )

    check_duplicate_questions(dataset)


def test_parse_and_filter_examples_strips_fences_and_skips_invalid_items():
    raw = """```json
    {
      "examples": [
        {
          "question": "How many rows are in the dataset?",
          "answer": "There are 4 rows.",
          "category": "data_summary",
          "difficulty": "beginner"
        },
        {
          "question": "Bad",
          "answer": "Invalid because question is too short and category invalid.",
          "category": "wrong_category",
          "difficulty": "beginner"
        }
      ]
    }
    ```"""

    parsed = parse_and_filter_examples(raw)
    assert len(parsed) == 1
    assert parsed[0].question == "How many rows are in the dataset?"


def test_parse_and_filter_examples_raises_on_malformed_json():
    with pytest.raises(ValueError, match="malformed JSON"):
        parse_and_filter_examples("{not valid json")


def test_deduplicate_examples_drops_duplicates_and_near_duplicates():
    examples = [
        TrainingExample(
            question="How many rows are in the dataset?",
            answer="There are 4 rows.",
            category="data_summary",
            difficulty="beginner",
        ),
        TrainingExample(
            question="How many rows are in the dataset?",
            answer="Duplicate exact.",
            category="data_summary",
            difficulty="beginner",
        ),
        TrainingExample(
            question="How many rows are in this dataset?",
            answer="Near duplicate.",
            category="data_summary",
            difficulty="beginner",
        ),
        TrainingExample(
            question="How many missing cells exist in the dataset?",
            answer="There is 1 missing cell.",
            category="data_quality",
            difficulty="beginner",
        ),
    ]

    unique = deduplicate_examples(examples)
    assert len(unique) == 2
    assert unique[0].question == "How many rows are in the dataset?"
    assert unique[1].question == "How many missing cells exist in the dataset?"


def test_generate_training_data_recovers_and_verifies(monkeypatch):
    df = pd.DataFrame({"product": ["Laptop", "Mouse", None], "price": [55000, 500, 1500]})
    profile = profile_dataset(df)

    batch_one = json.dumps({
        "examples": [
            {
                "question": "How many rows are in the dataset?",
                "answer": "There are 3 rows.",
                "category": "data_summary",
                "difficulty": "beginner",
            },
            {
                "question": "How many rows are in the dataset?",
                "answer": "Duplicate question.",
                "category": "data_summary",
                "difficulty": "beginner",
            },
            {
                "question": "Too",
                "answer": "Invalid short question.",
                "category": "bad_cat",
                "difficulty": "beginner",
            },
        ]
    })

    batch_two = json.dumps({
        "examples": [
            {
                "question": "How many missing cells are in the dataset?",
                "answer": "There are 99 missing cells.",
                "category": "data_quality",
                "difficulty": "beginner",
            }
        ]
    })

    responses = [batch_one, batch_two]

    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=responses.pop(0))

    class _FakeClient:
        def __init__(self, api_key):
            self.models = _FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(data_generator.genai, "Client", _FakeClient)

    result = generate_training_data(df=df, profile=profile, num_examples=2)
    assert len(result.examples) == 2
    assert result.examples[0].verification_status == "verified"
    assert result.examples[1].verification_status == "unsupported"


def test_generate_training_data_validates_inputs():
    df = pd.DataFrame({"a": [1, 2]})
    profile = profile_dataset(df)

    with pytest.raises(ValueError, match="between 1 and 20"):
        generate_training_data(df, profile, num_examples=0)

    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="empty dataset"):
        generate_training_data(empty_df, profile_dataset(empty_df), num_examples=2)


def test_generate_training_data_rejects_persistent_invalid_ai_responses(monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    profile = profile_dataset(df)

    responses = ["{bad json", json.dumps({"wrong_key": []})]

    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=responses.pop(0))

    class _FakeClient:
        def __init__(self, api_key):
            self.models = _FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(data_generator.genai, "Client", _FakeClient)

    with pytest.raises(ValueError, match="failed schema validation"):
        generate_training_data(df=df, profile=profile, num_examples=2, max_attempts=2)


def test_generate_training_data_handles_empty_ai_response(monkeypatch):
    df = pd.DataFrame({"a": [1, 2]})
    profile = profile_dataset(df)

    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text="")

    class _FakeClient:
        def __init__(self, api_key):
            self.models = _FakeModels()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(data_generator.genai, "Client", _FakeClient)

    with pytest.raises(RuntimeError, match="empty response"):
        generate_training_data(df=df, profile=profile, num_examples=2)
