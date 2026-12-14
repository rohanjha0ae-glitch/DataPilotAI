from pathlib import Path
import json

import altair as alt
import pandas as pd
import streamlit as st

from src.ai_engine import (
    analyze_dataset_with_verification,
    generate_quality_recommendations,
)
from src.data_generator import generate_training_data
from src.profiler import load_csv_dataframe, profile_dataset
from src.report_builder import (
    build_json_report,
    build_markdown_report,
    extract_quality_flags,
)
from src.sql_engine import run_query

SAMPLE_DATA_PATH = Path("sample_data/sales.csv")

# -----------------------------
# PAGE CONFIGURATION & STYLING
# -----------------------------

st.set_page_config(
    page_title="DataPilot AI",
    page_icon="🐦‍🔥",
    layout="wide",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 0.6rem;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🐦‍🔥 DataPilot AI")
st.caption("AI-Powered Data Quality, SQL Exploration & Training Data Assistant")
st.markdown("---")


def _reset_dataset_session_state() -> None:
    """Clear dataset-specific cached results when a different CSV is loaded."""
    for key in (
        "ai_analysis_result",
        "ai_quality_recommendations",
        "generated_training_data",
        "sql_result",
        "sql_error",
    ):
        st.session_state.pop(key, None)


def _quote_sql_identifier(column_name: str) -> str:
    """Safely double-quote a SQL identifier for DuckDB."""
    escaped = str(column_name).replace('"', '""')
    return f'"{escaped}"'


# -----------------------------
# SIDEBAR: DATASET SELECTION
# -----------------------------

st.sidebar.header("Dataset Source")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset",
    type=["csv"],
)

if uploaded_file is not None:
    st.session_state["use_sample_dataset"] = False

if SAMPLE_DATA_PATH.exists():
    if st.sidebar.button(
        "📊 Load Sample Dataset (sales.csv)",
        width="stretch",
    ):
        st.session_state["use_sample_dataset"] = True

use_sample = st.session_state.get("use_sample_dataset", False) and uploaded_file is None

if uploaded_file is None and not use_sample:
    st.info("Upload a CSV in the sidebar or click **Load Sample Dataset (sales.csv)** to explore immediately.")

    st.markdown(
        """
        ### Welcome to DataPilot AI!

        Inspect datasets, uncover data-quality issues, query tables with DuckDB SQL,
        generate grounded Gemini insights, and export validated training datasets.

        **Capabilities:**
        - Automated profiling (rows, columns, missing cells, duplicates, types)
        - Interactive Altair visualizations (distributions, categories, correlations)
        - Controlled DuckDB SQL Explorer with CSV export
        - Gemini-powered Q&A and prioritized data-quality recommendations
        - Pydantic-validated synthetic training-data generator with statistical fact-checking
        - Downloadable Markdown, JSON, and CSV reports
        """
    )
    st.stop()


# -----------------------------
# READ & PROFILE CSV
# -----------------------------

try:
    with st.spinner("Loading and profiling dataset..."):
        if uploaded_file is not None:
            dataset_name = uploaded_file.name
            active_dataset_id = f"upload:{uploaded_file.name}:{uploaded_file.size}"
            df = load_csv_dataframe(uploaded_file)
        else:
            dataset_name = SAMPLE_DATA_PATH.name
            active_dataset_id = f"sample:{SAMPLE_DATA_PATH}"
            df = load_csv_dataframe(SAMPLE_DATA_PATH)

except ValueError as e:
    st.warning(str(e))
    st.stop()
except Exception as e:
    st.error(f"Could not read CSV file: {e}")
    st.stop()

if st.session_state.get("active_dataset_id") != active_dataset_id:
    _reset_dataset_session_state()
    st.session_state["active_dataset_id"] = active_dataset_id
    st.session_state["sql_query_input"] = "SELECT * FROM dataset LIMIT 10"
    st.session_state["ai_question_input"] = ""

profile = profile_dataset(df)
memory_usage_kb = df.memory_usage(deep=True).sum() / 1024

with st.sidebar:
    st.markdown("---")
    st.subheader("Active Dataset")
    st.write(f"**File:** `{dataset_name}`")
    st.write(f"**Rows:** {profile['totalrows']:,}")
    st.write(f"**Columns:** {profile['totalcolumns']:,}")
    st.write(f"**Memory:** {memory_usage_kb:.2f} KB")

    if use_sample and st.button("Clear Sample Dataset", width="stretch"):
        st.session_state["use_sample_dataset"] = False
        _reset_dataset_session_state()
        st.session_state.pop("active_dataset_id", None)
        st.rerun()


# -----------------------------
# OVERVIEW METRICS
# -----------------------------

total_cells = max(profile["totalrows"] * profile["totalcolumns"], 1)
completeness_pct = max(
    0.0,
    100.0 - (profile["totalmissingcells"] / total_cells) * 100.0,
)

st.subheader(f"Dataset Overview — `{dataset_name}`")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Rows", f"{profile['totalrows']:,}")
col2.metric("Total Columns", f"{profile['totalcolumns']:,}")
col3.metric("Duplicate Rows", f"{profile['duplicaterows']:,}")
col4.metric("Missing Cells", f"{profile['totalmissingcells']:,}")
col5.metric("Completeness", f"{completeness_pct:.1f}%")


# -----------------------------
# DASHBOARD TABS
# -----------------------------

(
    overview_tab,
    viz_tab,
    preview_tab,
    quality_tab,
    sql_tab,
    ai_tab,
    training_tab,
) = st.tabs([
    "Overview",
    "Visualizations",
    "Data Preview",
    "Quality Report",
    "SQL Explorer",
    "AI Analysis",
    "Training Data Generator",
])


# -----------------------------
# OVERVIEW TAB
# -----------------------------

with overview_tab:
    st.subheader("Dataset Summary")

    summary_col1, summary_col2, summary_col3 = st.columns(3)
    summary_col1.write(f"**Shape:** {df.shape[0]:,} rows × {df.shape[1]:,} columns")
    summary_col2.write(f"**Memory Usage:** {memory_usage_kb:.2f} KB")
    summary_col3.write(
        f"**Numeric / Categorical Cols:** "
        f"{len(df.select_dtypes(include='number').columns)} / "
        f"{len(df.select_dtypes(exclude='number').columns)}"
    )

    st.subheader("Column Schema & Cardinality")
    schema_df = pd.DataFrame(profile["columns"]).rename(
        columns={
            "column": "Column",
            "dtype": "Data Type",
            "missingcount": "Missing Count",
            "missingpercent": "Missing %",
            "uniquecount": "Unique Values",
        }
    )
    st.dataframe(schema_df, width="stretch", hide_index=True)

    st.subheader("Missing Values by Column")
    missing_df = pd.DataFrame(profile["columns"])
    if profile["totalmissingcells"] > 0:
        missing_chart = (
            alt.Chart(missing_df)
            .mark_bar()
            .encode(
                x=alt.X("missingcount:Q", title="Missing Cell Count"),
                y=alt.Y("column:N", sort="-x", title="Column"),
                tooltip=["column", "missingcount", "missingpercent"],
            )
            .properties(height=max(200, min(420, len(missing_df) * 32)))
        )
        st.altair_chart(missing_chart, width="stretch")
    else:
        st.success("No missing values detected across any column!")


# -----------------------------
# VISUALIZATIONS TAB
# -----------------------------

with viz_tab:
    st.subheader("Interactive Dataset Visualizations")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    viz_col1, viz_col2 = st.columns(2)

    with viz_col1:
        st.markdown("#### Numeric Distribution")
        if numeric_cols:
            selected_num = st.selectbox(
                "Select a numeric column",
                options=numeric_cols,
                key="viz_numeric_col",
            )
            num_series = df[selected_num].dropna()
            if num_series.empty:
                st.info(f"Column `{selected_num}` has only missing values.")
            else:
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Mean", f"{num_series.mean():.2f}")
                m2.metric("Median", f"{num_series.median():.2f}")
                m3.metric("Min", f"{num_series.min():.2f}")
                m4.metric("Max", f"{num_series.max():.2f}")

                hist_df = pd.DataFrame({"value": num_series})
                hist_chart = (
                    alt.Chart(hist_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("value:Q", bin=alt.Bin(maxbins=20), title=str(selected_num)),
                        y=alt.Y("count()", title="Row Count"),
                        tooltip=[alt.Tooltip("count()", title="Rows")],
                    )
                    .properties(height=300)
                )
                st.altair_chart(hist_chart, width="stretch")
        else:
            st.info("No numeric columns available for distribution plots.")

    with viz_col2:
        st.markdown("#### Categorical Breakdown")
        cat_candidates = categorical_cols or df.columns.astype(str).tolist()
        if cat_candidates:
            selected_cat = st.selectbox(
                "Select a column for value counts",
                options=cat_candidates,
                key="viz_categorical_col",
            )
            counts_df = (
                df[selected_cat]
                .fillna("(Missing)")
                .astype(str)
                .value_counts()
                .head(15)
                .reset_index()
            )
            counts_df.columns = ["Value", "Count"]

            cat_chart = (
                alt.Chart(counts_df)
                .mark_bar()
                .encode(
                    x=alt.X("Count:Q", title="Row Count"),
                    y=alt.Y("Value:N", sort="-x", title=str(selected_cat)),
                    tooltip=["Value", "Count"],
                )
                .properties(height=300)
            )
            st.altair_chart(cat_chart, width="stretch")
        else:
            st.info("No columns available for value-count charts.")

    if len(numeric_cols) >= 2:
        st.markdown("---")
        st.markdown("#### Numeric Correlation Matrix")
        corr_df = (
            df[numeric_cols]
            .corr(numeric_only=True)
            .reset_index()
            .melt(id_vars="index", var_name="Column B", value_name="Correlation")
            .rename(columns={"index": "Column A"})
        )
        corr_df["CorrelationLabel"] = corr_df["Correlation"].map(
            lambda v: f"{v:.2f}" if pd.notna(v) else "N/A"
        )
        heatmap = (
            alt.Chart(corr_df)
            .mark_rect()
            .encode(
                x=alt.X("Column A:N", title=""),
                y=alt.Y("Column B:N", title=""),
                color=alt.Color(
                    "Correlation:Q",
                    scale=alt.Scale(scheme="redblue", domain=[-1, 1]),
                ),
                tooltip=["Column A", "Column B", "CorrelationLabel"],
            )
            .properties(height=max(260, min(460, len(numeric_cols) * 55)))
        )
        text = heatmap.mark_text(baseline="middle").encode(
            text="CorrelationLabel:N",
            color=alt.value("black"),
        )
        st.altair_chart(heatmap + text, width="stretch")


# -----------------------------
# DATA PREVIEW TAB
# -----------------------------

with preview_tab:
    st.subheader("Dataset Preview")

    selected_columns = st.multiselect(
        "Filter columns to display",
        options=df.columns.tolist(),
        default=df.columns.tolist(),
    )

    preview_df = df[selected_columns] if selected_columns else df

    if len(df) <= 5:
        preview_rows = len(df)
        st.caption(f"Showing all {len(df)} row(s).")
    else:
        preview_rows = st.slider(
            "Number of rows to display",
            min_value=5,
            max_value=min(100, len(df)),
            value=min(20, len(df)),
        )

    st.dataframe(preview_df.head(preview_rows), width="stretch")
    st.caption(f"Showing {min(preview_rows, len(df))} of {len(df):,} rows.")


# -----------------------------
# QUALITY REPORT TAB
# -----------------------------

with quality_tab:
    st.subheader("Data Quality Analysis")

    flags = extract_quality_flags(profile)
    for flag in flags:
        if flag.startswith("No missing"):
            st.success(flag)
        else:
            st.warning(flag)

    report_df = pd.DataFrame(profile["columns"])
    st.dataframe(report_df, width="stretch", hide_index=True)

    st.markdown("### Downloadable Reports")
    st.caption(
        "Markdown and JSON reports automatically include any AI Analysis or "
        "Quality Recommendations generated in this session."
    )

    md_report = build_markdown_report(
        dataset_name=dataset_name,
        df=df,
        profile=profile,
        ai_analysis=st.session_state.get("ai_analysis_result"),
        quality_recommendations=st.session_state.get("ai_quality_recommendations"),
    )
    json_report = build_json_report(
        dataset_name=dataset_name,
        df=df,
        profile=profile,
        ai_analysis=st.session_state.get("ai_analysis_result"),
        quality_recommendations=st.session_state.get("ai_quality_recommendations"),
        training_summary=st.session_state.get("generated_training_data"),
    )

    dl_col1, dl_col2, dl_col3 = st.columns(3)
    with dl_col1:
        st.download_button(
            "Download Quality Table (CSV)",
            data=report_df.to_csv(index=False),
            file_name="datapilot_quality_report.csv",
            mime="text/csv",
            width="stretch",
        )
    with dl_col2:
        st.download_button(
            "Download Full Report (Markdown)",
            data=md_report,
            file_name="datapilot_analysis_report.md",
            mime="text/markdown",
            width="stretch",
        )
    with dl_col3:
        st.download_button(
            "Download Full Report (JSON)",
            data=json_report,
            file_name="datapilot_analysis_report.json",
            mime="application/json",
            width="stretch",
        )


# -----------------------------
# SQL EXPLORER TAB
# -----------------------------

with sql_tab:
    st.subheader("SQL Explorer")
    st.caption(
        "Explore your dataset with read-only DuckDB SQL (`SELECT` only, capped at 1,000 rows). "
        "Table name: `dataset`."
    )

    first_col = _quote_sql_identifier(df.columns[0])
    preset_sql_1 = "SELECT * FROM dataset LIMIT 10"
    preset_sql_2 = "SELECT COUNT(*) AS total_rows FROM dataset"
    preset_sql_3 = (
        f"SELECT {first_col}, COUNT(*) AS row_count\n"
        f"FROM dataset\n"
        f"GROUP BY {first_col}\n"
        f"ORDER BY row_count DESC\n"
        f"LIMIT 10"
    )

    p_col1, p_col2, p_col3 = st.columns(3)
    if p_col1.button("Preset: First 10 Rows", width="stretch"):
        st.session_state["sql_query_input"] = preset_sql_1
    if p_col2.button("Preset: Total Row Count", width="stretch"):
        st.session_state["sql_query_input"] = preset_sql_2
    if p_col3.button(f"Preset: Group by {df.columns[0]}", width="stretch"):
        st.session_state["sql_query_input"] = preset_sql_3

    query = st.text_area(
        "Write your SQL query",
        key="sql_query_input",
        height=130,
    )

    if st.button("▶ Execute SQL", type="primary"):
        try:
            with st.spinner("Running DuckDB query..."):
                result = run_query(df, query)
            st.session_state["sql_result"] = result
            st.session_state.pop("sql_error", None)
        except Exception as e:
            st.session_state["sql_error"] = str(e)
            st.session_state.pop("sql_result", None)

    if st.session_state.get("sql_error"):
        st.error(f"SQL execution failed: {st.session_state['sql_error']}")

    stored_sql_result = st.session_state.get("sql_result")
    if stored_sql_result is not None:
        st.success(f"Query executed successfully. {len(stored_sql_result):,} row(s) returned.")
        st.dataframe(stored_sql_result, width="stretch")
        st.download_button(
            "Download Query Results (CSV)",
            data=stored_sql_result.to_csv(index=False),
            file_name="datapilot_query_results.csv",
            mime="text/csv",
        )


# -----------------------------
# AI ANALYSIS TAB
# -----------------------------

with ai_tab:
    st.subheader("🤖 DataPilot AI Analysis")
    st.write(
        "Ask natural-language questions about your uploaded dataset "
        "or generate prioritized data-quality recommendations using Gemini."
    )

    q_col1, q_col2, q_col3 = st.columns(3)
    if q_col1.button("Preset: Rows & Missing Cells", width="stretch"):
        st.session_state["ai_question_input"] = (
            "How many rows and missing cells are in this dataset?"
        )
    if q_col2.button("Preset: Data Quality Issues", width="stretch"):
        st.session_state["ai_question_input"] = (
            "What are the main data quality issues in this dataset?"
        )
    if q_col3.button("Preset: Column Summary", width="stretch"):
        st.session_state["ai_question_input"] = (
            "Summarize the columns, data types, and unique values in this dataset."
        )

    question = st.text_area(
        "Ask DataPilot AI",
        key="ai_question_input",
        placeholder="Example: How many rows and missing cells are in this dataset?",
        height=120,
    )

    ai_col1, ai_col2 = st.columns(2)
    with ai_col1:
        analyze_clicked = st.button(
            "✨ Analyze Dataset",
            type="primary",
            width="stretch",
        )
    with ai_col2:
        recommend_clicked = st.button(
            "🩺 Generate Quality Recommendations",
            width="stretch",
        )

    if analyze_clicked:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("DataPilot AI is analyzing your dataset..."):
                    analysis_result = analyze_dataset_with_verification(
                        df=df,
                        profile=profile,
                        question=question,
                    )
                st.session_state["ai_analysis_result"] = analysis_result
                st.success("Analysis completed!")
            except Exception as e:
                st.error(f"AI analysis failed: {e}")

    if recommend_clicked:
        try:
            with st.spinner("DataPilot AI is generating data-quality recommendations..."):
                recommendations = generate_quality_recommendations(
                    df=df,
                    profile=profile,
                )
            st.session_state["ai_quality_recommendations"] = recommendations
            st.success("Data-quality recommendations generated!")
        except Exception as e:
            st.error(f"Failed to generate recommendations: {e}")

    stored_analysis = st.session_state.get("ai_analysis_result")
    if stored_analysis:
        st.subheader("AI Analysis Results")
        st.markdown(stored_analysis["answer"])

        verification = stored_analysis.get("verification", {})
        status = verification.get("status", "needs_review")
        details = verification.get("details", "No verification details available.")

        if status == "verified":
            st.success(f"Fact Check: Verified — {details}")
        elif status == "unsupported":
            st.error(f"Fact Check: Unsupported — {details}")
        else:
            st.info(f"Fact Check: Needs Review — {details}")

    stored_recommendations = st.session_state.get("ai_quality_recommendations")
    if stored_recommendations:
        st.markdown("---")
        st.subheader("Data-Quality Recommendations")
        st.markdown(stored_recommendations)


# -----------------------------
# TRAINING DATA GENERATOR TAB
# -----------------------------

with training_tab:
    st.subheader("Training Data Generator")
    st.write(
        "Generate schema-validated, deduplicated question-answer training examples "
        "from your dataset using Gemini AI."
    )

    num_examples = st.slider(
        "Number of training examples",
        min_value=1,
        max_value=20,
        value=5,
    )

    if st.button("Generate Training Data", type="primary"):
        try:
            with st.spinner("Gemini is generating and verifying training examples..."):
                generated = generate_training_data(
                    df=df,
                    profile=profile,
                    num_examples=num_examples,
                )
                st.session_state["generated_training_data"] = generated.model_dump()
            st.success(
                f"Successfully generated {len(generated.examples)} training examples!"
            )
        except Exception as e:
            st.error(f"Generation failed: {e}")

    generated_data = st.session_state.get("generated_training_data")
    if generated_data:
        examples = generated_data["examples"]
        st.markdown("---")
        st.subheader("Generated Training Examples")

        training_df = pd.DataFrame(examples)
        status_counts = training_df["verification_status"].value_counts()

        verified_count = int(status_counts.get("verified", 0))
        unsupported_count = int(status_counts.get("unsupported", 0))
        review_count = int(status_counts.get("needs_review", 0))

        st.subheader("Verification Summary")
        m_col1, m_col2, m_col3 = st.columns(3)
        m_col1.metric("Verified", verified_count)
        m_col2.metric("Unsupported", unsupported_count)
        m_col3.metric("Needs Review", review_count)

        status_chart_df = pd.DataFrame([
            {"Status": "Verified", "Count": verified_count},
            {"Status": "Needs Review", "Count": review_count},
            {"Status": "Unsupported", "Count": unsupported_count},
        ])
        status_chart = (
            alt.Chart(status_chart_df)
            .mark_bar()
            .encode(
                x=alt.X("Status:N", sort=["Verified", "Needs Review", "Unsupported"]),
                y=alt.Y("Count:Q", title="Examples"),
                color=alt.Color(
                    "Status:N",
                    scale=alt.Scale(
                        domain=["Verified", "Needs Review", "Unsupported"],
                        range=["#2e7d32", "#ed6c02", "#d32f2f"],
                    ),
                    legend=None,
                ),
                tooltip=["Status", "Count"],
            )
            .properties(height=220)
        )
        st.altair_chart(status_chart, width="stretch")

        display_df = training_df.copy()
        display_df["verification_status"] = (
            display_df["verification_status"]
            .map({
                "verified": "Verified",
                "unsupported": "Unsupported",
                "needs_review": "Needs Review",
            })
            .fillna("Unknown")
        )

        st.subheader("Training Examples")
        st.dataframe(display_df, width="stretch", hide_index=True)

        st.subheader("Verification Details")
        for index, example in enumerate(examples):
            status = example.get("verification_status", "needs_review")
            details = example.get(
                "verification_details",
                "No verification details available.",
            )
            if status == "verified":
                status_label = "Verified"
            elif status == "unsupported":
                status_label = "Unsupported"
            else:
                status_label = "Needs Review"

            with st.expander(f"Example {index + 1} — {status_label}"):
                st.write("**Question:**", example.get("question", ""))
                st.write("**Answer:**", example.get("answer", ""))
                st.write("**Verification status:**", status_label)
                st.write("**Verification details:**", details)

        export_col1, export_col2 = st.columns(2)
        json_data = json.dumps(generated_data, indent=4, ensure_ascii=False)
        csv_data = training_df.to_csv(index=False)

        with export_col1:
            st.download_button(
                "Download Training Data (JSON)",
                data=json_data,
                file_name="datapilot_training_data.json",
                mime="application/json",
                width="stretch",
            )
        with export_col2:
            st.download_button(
                "Download Training Data (CSV)",
                data=csv_data,
                file_name="datapilot_training_data.csv",
                mime="text/csv",
                width="stretch",
            )