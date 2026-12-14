
import pytest
from pydantic import ValidationError

from src.schemas import TrainingExample, TrainingDataset


def test_valid_training_example():

    example = TrainingExample(
        question="How many missing values exist?",
        answer="There is one missing value.",
        category="data_quality",
        difficulty="beginner"
    )

    assert example.category == "data_quality"


def test_invalid_category():

    with pytest.raises(ValidationError):

        TrainingExample(
            question="Analyze the dataset",
            answer="The dataset contains missing values.",
            category="invalid_category",
            difficulty="beginner"
        )


def test_missing_required_field():

    with pytest.raises(ValidationError):

        TrainingExample(
            question="Analyze this dataset",
            category="data_quality",
            difficulty="beginner"
        )


def test_valid_training_dataset():

    dataset = TrainingDataset(
        examples=[
            TrainingExample(
                question="How many rows exist?",
                answer="The dataset has 20 rows.",
                category="data_summary",
                difficulty="beginner"
            )
        ]
    )

    assert len(dataset.examples) == 1


def test_empty_training_dataset():

    with pytest.raises(ValidationError):
        TrainingDataset(examples=[])


def test_forbids_extra_fields_on_example_and_dataset():
    with pytest.raises(ValidationError):
        TrainingExample(
            question="How many rows exist?",
            answer="The dataset has 20 rows.",
            category="data_summary",
            difficulty="beginner",
            unexpected_field="nope",
        )

    with pytest.raises(ValidationError):
        TrainingDataset(
            examples=[
                TrainingExample(
                    question="How many rows exist?",
                    answer="The dataset has 20 rows.",
                    category="data_summary",
                    difficulty="beginner",
                )
            ],
            extra_meta="nope",
        )


def test_rejects_short_question_or_invalid_difficulty():
    with pytest.raises(ValidationError):
        TrainingExample(
            question="Hi?",
            answer="Too short question.",
            category="data_summary",
            difficulty="beginner",
        )

    with pytest.raises(ValidationError):
        TrainingExample(
            question="How many rows exist?",
            answer="20 rows.",
            category="data_summary",
            difficulty="expert",
        )
