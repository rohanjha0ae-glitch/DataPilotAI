import json
from datetime import datetime, timezone
import pandas as pd


def extract_quality_flags(profile: dict) -> list[str]:
    """Identify rule-based data-quality observations from a dataset profile."""
    flags: list[str] = []
    total_rows = profile.get("totalrows", 0)
    duplicate_rows = profile.get("duplicaterows", 0)

    if duplicate_rows > 0:
        flags.append(f"Found {duplicate_rows:,} duplicate row(s).")

    for col in profile.get("columns", []):
        name = col["column"]
        missing_count = col.get("missingcount", 0)
        missing_pct = col.get("missingpercent", 0.0)
        unique_count = col.get("uniquecount", 0)

        if missing_count > 0:
            flags.append(
                f"Column `{name}` has {missing_count:,} missing value(s) ({missing_pct:.2f}%)."
            )
        if total_rows > 1 and unique_count == 1:
            flags.append(f"Column `{name}` is constant (only 1 unique non-null value).")
        elif total_rows > 0 and unique_count == 0:
            flags.append(f"Column `{name}` contains only null values.")

    if not flags:
        flags.append("No missing values, duplicate rows, or constant columns detected.")

    return flags


def build_json_report(
    dataset_name: str,
    df: pd.DataFrame,
    profile: dict,
    ai_analysis: dict | None = None,
    quality_recommendations: str | None = None,
    training_summary: dict | None = None,
) -> str:
    """Build a structured JSON dataset quality and AI analysis report."""
    memory_kb = round(float(df.memory_usage(deep=True).sum() / 1024), 2)
    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "overview": {
            "total_rows": profile.get("totalrows", 0),
            "total_columns": profile.get("totalcolumns", 0),
            "duplicate_rows": profile.get("duplicaterows", 0),
            "total_missing_cells": profile.get("totalmissingcells", 0),
            "memory_usage_kb": memory_kb,
        },
        "quality_flags": extract_quality_flags(profile),
        "columns": profile.get("columns", []),
        "ai_analysis": ai_analysis,
        "quality_recommendations": quality_recommendations,
        "training_data_summary": training_summary,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def build_markdown_report(
    dataset_name: str,
    df: pd.DataFrame,
    profile: dict,
    ai_analysis: dict | None = None,
    quality_recommendations: str | None = None,
) -> str:
    """Build a human-readable Markdown dataset quality and AI analysis report."""
    memory_kb = df.memory_usage(deep=True).sum() / 1024
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    flags = extract_quality_flags(profile)

    lines = [
        f"# DataPilot AI — Dataset Analysis Report",
        "",
        f"- **Dataset:** `{dataset_name}`",
        f"- **Generated:** {timestamp}",
        f"- **Rows:** {profile.get('totalrows', 0):,}",
        f"- **Columns:** {profile.get('totalcolumns', 0):,}",
        f"- **Duplicate Rows:** {profile.get('duplicaterows', 0):,}",
        f"- **Missing Cells:** {profile.get('totalmissingcells', 0):,}",
        f"- **Memory Usage:** {memory_kb:.2f} KB",
        "",
        "## Data Quality Findings",
        "",
    ]

    for flag in flags:
        lines.append(f"- {flag}")

    lines.extend([
        "",
        "## Column Profile",
        "",
        "| Column | Data Type | Missing Count | Missing % | Unique Values |",
        "|---|---|---:|---:|---:|",
    ])

    for col in profile.get("columns", []):
        col_name = str(col["column"]).replace("|", "\\|")
        lines.append(
            f"| `{col_name}` | `{col['dtype']}` | {col['missingcount']:,} | "
            f"{col['missingpercent']:.2f}% | {col['uniquecount']:,} |"
        )

    if ai_analysis:
        verification = ai_analysis.get("verification", {})
        lines.extend([
            "",
            "## AI Analysis Q&A",
            "",
            f"**Question:** {ai_analysis.get('question', '')}",
            "",
            f"**Fact Check:** `{verification.get('status', 'needs_review')}` — "
            f"{verification.get('details', '')}",
            "",
            ai_analysis.get("answer", ""),
        ])

    if quality_recommendations:
        lines.extend([
            "",
            "## AI Data-Quality Recommendations",
            "",
            quality_recommendations,
        ])

    lines.append("")
    return "\n".join(lines)
