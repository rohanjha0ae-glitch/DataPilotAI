
import pytest

from src.data_generator import check_duplicate_questions
from src.schemas import TrainingDataset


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

