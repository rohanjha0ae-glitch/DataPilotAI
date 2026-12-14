from io import BytesIO, StringIO

import pandas as pd
import pytest

from src.profiler import load_csv_dataframe, profile_dataset


def test_profile_dataset_basic_statistics():
    df = pd.DataFrame({
        "product": ["Laptop", "Mouse", "Keyboard", None],
        "quantity": [2, 5, 3, 1],
    })
    # Add an exact duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    profile = profile_dataset(df)

    assert profile["totalrows"] == 5
    assert profile["totalcolumns"] == 2
    assert profile["duplicaterows"] == 1
    assert profile["totalmissingcells"] == 1

    cols = {col["column"]: col for col in profile["columns"]}
    assert cols["product"]["missingcount"] == 1
    assert cols["product"]["missingpercent"] == 20.0
    assert cols["product"]["uniquecount"] == 3
    assert cols["quantity"]["uniquecount"] == 4


def test_profile_empty_and_zero_row_datasets():
    empty_profile = profile_dataset(pd.DataFrame())
    assert empty_profile == {
        "totalrows": 0,
        "totalcolumns": 0,
        "duplicaterows": 0,
        "totalmissingcells": 0,
        "columns": [],
    }

    zero_rows_df = pd.DataFrame({"a": pd.Series(dtype="int64"), "b": pd.Series(dtype="object")})
    zero_profile = profile_dataset(zero_rows_df)
    assert zero_profile["totalrows"] == 0
    assert zero_profile["totalcolumns"] == 2
    assert zero_profile["columns"][0]["missingpercent"] == 0.0


def test_profile_unusual_column_types_and_unhashable_values():
    df = pd.DataFrame({
        101: [True, False, True],
        "created_at": pd.to_datetime(["2026-01-01", "2026-01-02", None]),
        "all_null": [None, None, None],
        "tags": [["a", "b"], ["a", "b"], ["c"]],
    })

    profile = profile_dataset(df)

    assert profile["totalrows"] == 3
    assert profile["totalcolumns"] == 4
    assert profile["duplicaterows"] == 0
    assert profile["totalmissingcells"] == 4

    cols = {col["column"]: col for col in profile["columns"]}
    assert cols["101"]["uniquecount"] == 2
    assert cols["created_at"]["missingcount"] == 1
    assert cols["all_null"]["uniquecount"] == 0
    assert cols["tags"]["uniquecount"] == 2


def test_load_csv_dataframe_valid_and_malformed_inputs():
    valid_csv = StringIO("a,b\n1,hello\n2,world\n")
    df = load_csv_dataframe(valid_csv)
    assert df.shape == (2, 2)

    with pytest.raises(ValueError, match="empty"):
        load_csv_dataframe(StringIO(""))

    with pytest.raises(ValueError, match="no data rows"):
        load_csv_dataframe(StringIO("col1,col2\n"))

    malformed_csv = StringIO('a,b\n1,2\n3,4,5\n')
    with pytest.raises(ValueError, match="Could not parse CSV"):
        load_csv_dataframe(malformed_csv)

    bad_utf8 = BytesIO(b"\xff\xfe\x00\x00invalid")
    with pytest.raises(ValueError, match="Could not parse CSV"):
        load_csv_dataframe(bad_utf8)
