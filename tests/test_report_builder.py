import json

import pandas as pd

from src.profiler import profile_dataset
from src.report_builder import (
    build_json_report,
    build_markdown_report,
    extract_quality_flags,
)


def test_extract_quality_flags_detects_missing_duplicates_and_constants():
    df = pd.DataFrame({
        "product": ["Laptop", "Laptop", None],
        "region": ["IN", "IN", "IN"],
    })
    profile = profile_dataset(df)
    flags = extract_quality_flags(profile)

    joined = "\n".join(flags)
    assert "duplicate row" in joined
    assert "missing value" in joined
    assert "constant" in joined


def test_extract_quality_flags_clean_dataset():
    df = pd.DataFrame({"id": [1, 2, 3], "name": ["A", "B", "C"]})
    flags = extract_quality_flags(profile_dataset(df))
    assert flags == ["No missing values, duplicate rows, or constant columns detected."]


def test_build_markdown_and_json_reports_include_ai_sections():
    df = pd.DataFrame({"order_id": [1, 2], "product": ["Laptop", None]})
    profile = profile_dataset(df)
    ai_analysis = {
        "question": "How many rows are in the dataset?",
        "answer": "There are 2 rows.",
        "verification": {"status": "verified", "details": "Matched row count."},
    }
    recommendations = "- Impute or drop missing product values."

    md = build_markdown_report(
        dataset_name="sales.csv",
        df=df,
        profile=profile,
        ai_analysis=ai_analysis,
        quality_recommendations=recommendations,
    )
    assert "# DataPilot AI — Dataset Analysis Report" in md
    assert "`sales.csv`" in md
    assert "## AI Analysis Q&A" in md
    assert "verified" in md
    assert "## AI Data-Quality Recommendations" in md

    raw_json = build_json_report(
        dataset_name="sales.csv",
        df=df,
        profile=profile,
        ai_analysis=ai_analysis,
        quality_recommendations=recommendations,
    )
    parsed = json.loads(raw_json)
    assert parsed["dataset_name"] == "sales.csv"
    assert parsed["overview"]["total_rows"] == 2
    assert parsed["ai_analysis"]["verification"]["status"] == "verified"
