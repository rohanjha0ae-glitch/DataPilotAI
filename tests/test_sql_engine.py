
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


def test_reject_empty_query(sample_df):
    with pytest.raises(ValueError, match="enter a SQL query"):
        run_query(sample_df, "   ")


def test_trailing_sql_comment_succeeds(sample_df):
    result = run_query(
        sample_df,
        "SELECT product FROM dataset -- trailing comment",
    )
    assert len(result) == 4


def test_query_enforces_1000_row_limit():
    large_df = pd.DataFrame({"id": range(1500)})
    result = run_query(large_df, "SELECT * FROM dataset")
    assert len(result) == 1000


def test_empty_dataframe_sql_query():
    empty_df = pd.DataFrame({"a": pd.Series(dtype="int64")})
    result = run_query(empty_df, "SELECT * FROM dataset")
    assert result.empty
    assert list(result.columns) == ["a"]


def test_reject_ddl_statements(sample_df):
    with pytest.raises(ValueError, match="Only SELECT"):
        run_query(sample_df, "CREATE TABLE evil (x INT)")
