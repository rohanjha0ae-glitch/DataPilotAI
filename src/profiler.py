import pandas as pd


def load_csv_dataframe(source) -> pd.DataFrame:
    """Load a CSV file path or file-like object into a non-empty DataFrame."""
    if hasattr(source, "seek"):
        source.seek(0)

    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(
            f"Could not parse CSV file. Please verify its encoding and formatting: {exc}"
        ) from exc

    if df.empty or len(df.columns) == 0:
        raise ValueError("The CSV file contains no data rows.")

    return df


def _safe_duplicated_count(df: pd.DataFrame) -> int:
    """Count duplicate rows safely even when columns contain unhashable objects."""
    try:
        return int(df.duplicated().sum())
    except TypeError:
        normalized = df.map(
            lambda val: repr(val) if isinstance(val, (list, dict, set)) else val
        )
        return int(normalized.duplicated().sum())


def _safe_nunique(series: pd.Series) -> int:
    """Count unique non-null values safely even for unhashable cell values."""
    try:
        return int(series.nunique())
    except TypeError:
        normalized = series.map(
            lambda val: repr(val) if isinstance(val, (list, dict, set)) else val
        )
        return int(normalized.nunique())


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a data-quality profile summary for a DataFrame."""
    totalrows, totalcolumns = df.shape
    missing = df.isnull().sum()
    duplicaterows = _safe_duplicated_count(df) if totalcolumns > 0 else 0

    columnreport = []

    for column in df.columns:
        series = df[column]
        missing_count = int(series.isnull().sum())

        columnreport.append({
            "column": str(column),
            "dtype": str(series.dtype),
            "missingcount": missing_count,
            "missingpercent": round(
                float(series.isnull().mean() * 100), 2
            ) if totalrows else 0.0,
            "uniquecount": _safe_nunique(series),
        })

    return {
        "totalrows": totalrows,
        "totalcolumns": totalcolumns,
        "duplicaterows": duplicaterows,
        "totalmissingcells": int(missing.sum()) if totalcolumns > 0 else 0,
        "columns": columnreport,
    }
