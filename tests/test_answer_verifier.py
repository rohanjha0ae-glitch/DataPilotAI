import pandas as pd

from src.answer_verifier import verify_generated_answer


def test_correct_multi_column_unique_counts_are_verified():
    df = pd.DataFrame({
        "order_id": [1, 2, 3],
        "product": ["A", "B", "A"]
    })

    result = verify_generated_answer(
        question="What are the unique counts for all columns?",
        answer="order_id has 3 and product has 2 unique values.",
        df=df
    )

    assert result["status"] == "verified"


def test_incorrect_multi_column_unique_counts_are_unsupported():
    df = pd.DataFrame({
        "order_id": [1, 2, 3],
        "product": ["A", "B", "A"]
    })

    result = verify_generated_answer(
        question="What are the unique counts for all columns?",
        answer="order_id has 3 and product has 3 unique values.",
        df=df
    )

    assert result["status"] == "unsupported"


def test_correct_row_count_is_verified():
    df = pd.DataFrame({"name": ["A", "B", "C"]})

    result = verify_generated_answer(
        "How many rows are in the dataset?",
        "The dataset contains 3 rows.",
        df
    )

    assert result["status"] == "verified"


def test_incorrect_row_count_is_unsupported():
    df = pd.DataFrame({"name": ["A", "B", "C"]})

    result = verify_generated_answer(
        "How many rows are in the dataset?",
        "The dataset contains 10 rows.",
        df
    )

    assert result["status"] == "unsupported"


def test_unsupported_question_needs_review():
    df = pd.DataFrame({"name": ["A", "B", "C"]})

    result = verify_generated_answer(
        "What is the purpose of this dataset?",
        "It stores customer information.",
        df
    )

    assert result["status"] == "needs_review"


def test_empty_dataset_needs_review():
    df = pd.DataFrame()

    result = verify_generated_answer(
        "How many rows are in the dataset?",
        "There are 0 rows.",
        df
    )

    assert result["status"] == "needs_review"


def test_column_word_boundary_prevents_false_substring_match():
    df = pd.DataFrame({"id": [1, 2], "status": ["valid", "invalid"]})

    result = verify_generated_answer(
        question="How many unique values are in valid records?",
        answer="id has 2 unique values.",
        df=df,
    )

    assert result["status"] == "needs_review"


def test_multi_stat_question_matches_question_order():
    df = pd.DataFrame({"product": ["Laptop", "Mouse", None]})

    result = verify_generated_answer(
        question="How many rows and missing cells are in the dataset?",
        answer="There are 3 rows and 1 missing cell.",
        df=df,
    )

    assert result["status"] == "verified"
