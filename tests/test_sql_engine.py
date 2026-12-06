
import pandas as pd
import pytest

from src.sql_engine import run_query


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "product": ["Laptop", "Mouse", "Laptop", "Keyboard"],
        "quantity": [2, 5, 1, 3],
        "price": [55000, 500, 55000, 1500]
    })


def test_select_query(sample_df):
    result = run_query(
        sample_df,
        "SELECT * FROM dataset"
    )

    assert len(result) == 4
    assert "product" in result.columns


def test_group_by_query(sample_df):
    result = run_query(
        sample_df,
        """
        SELECT product, SUM(quantity) AS total_units
        FROM dataset
        GROUP BY product
        """
    )

    assert len(result) == 3


def test_reject_delete(sample_df):
    with pytest.raises(ValueError):
        run_query(sample_df, "DELETE FROM dataset")


def test_reject_multiple_statements(sample_df):
    with pytest.raises(ValueError):
        run_query(
            sample_df,
            "SELECT * FROM dataset; SELECT 1"
        )
