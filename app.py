
import streamlit as st
import pandas as pd
import json

from src.profiler import profile_dataset
from src.ai_engine import analyze_dataset
from src.data_generator import generate_training_data

# -----------------------------
# PAGE CONFIGURATION
# -----------------------------

st.set_page_config(
    page_title="DataPilot AI",
    page_icon="🐦‍🔥",
    layout="wide",
)

st.title("🐦‍🔥 DataPilot AI")
st.caption("AI-Powered Data Quality & Dataset Analysis Tool")

st.markdown("---")


# -----------------------------
# DATASET UPLOAD
# -----------------------------

st.sidebar.header("Dataset Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload a CSV to get started.")

    st.markdown("""
    ### Welcome to DataPilot AI!

    Analyze your datasets, identify data quality issues,
    explore data using SQL, and get AI-powered insights.

    **Features:**
    - CSV dataset upload
    - Automated data profiling
    - Missing value detection
    - Duplicate detection
    - SQL exploration with DuckDB
    - AI-powered dataset analysis using Gemini
    """)

    st.stop()


# -----------------------------
# READ CSV
# -----------------------------

try:
    df = pd.read_csv(uploaded_file)

    if df.empty:
        st.warning("Your CSV file contains no data.")
        st.stop()

except Exception as e:
    st.error(f"Could not read CSV file: {e}")
    st.stop()


# -----------------------------
# DATA PROFILING
# -----------------------------

profile = profile_dataset(df)


# -----------------------------
# OVERVIEW METRICS
# -----------------------------

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Rows",
    f"{profile['totalrows']:,}"
)

col2.metric(
    "Total Columns",
    f"{profile['totalcolumns']:,}"
)

col3.metric(
    "Duplicate Rows",
    f"{profile['duplicaterows']:,}"
)

col4.metric(
    "Missing Cells",
    f"{profile['totalmissingcells']:,}"
)


# -----------------------------
# DASHBOARD TABS
# -----------------------------

overview_tab, preview_tab, quality_tab, sql_tab, ai_tab, training_tab = st.tabs([
    "Overview",
    "Data Preview",
    "Quality Report",
    "SQL Explorer",
    "AI Analysis",
    "Training Data Generator"
])


# -----------------------------
# OVERVIEW TAB
# -----------------------------

with overview_tab:

    st.subheader("Dataset Summary")

    st.write(f"**Rows:** {df.shape[0]}")
    st.write(f"**Columns:** {df.shape[1]}")

    memory_usage = df.memory_usage(deep=True).sum() / 1024

    st.write(f"**Memory usage:** {memory_usage:.2f} KB")

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(
        dtype_df,
        use_container_width=True
    )

    st.subheader("Missing Values by Column")

    missing_df = pd.DataFrame(profile["columns"])

    if profile["totalmissingcells"] > 0:

        chart_df = missing_df.set_index("column")[
            "missingcount"
        ]

        st.bar_chart(chart_df)

    else:
        st.success("No missing values detected!")


# -----------------------------
# DATA PREVIEW TAB
# -----------------------------

with preview_tab:

    st.subheader("Dataset Preview")

    preview_rows = st.slider(
        "Number of rows to display",
        min_value=min(5, len(df)),
        max_value=min(100, len(df)),
        value=min(20, len(df))
    )

    st.dataframe(
        df.head(preview_rows),
        use_container_width=True
    )

    st.caption(
        f"Showing {min(preview_rows, len(df))} "
        f"of {len(df)} rows."
    )


# -----------------------------
# QUALITY REPORT TAB
# -----------------------------

with quality_tab:

    st.subheader("Data Quality Analysis")

    report_df = pd.DataFrame(profile["columns"])

    st.dataframe(
        report_df,
        use_container_width=True
    )

    if profile["duplicaterows"] > 0:

        st.warning(
            f"{profile['duplicaterows']} duplicate rows detected."
        )

    else:
        st.success("No duplicate rows detected.")

    if profile["totalmissingcells"] > 0:

        st.warning(
            f"{profile['totalmissingcells']} missing cells detected."
        )

    else:
        st.success("No missing cells detected.")

    st.download_button(
        "Download Quality Report",
        data=report_df.to_csv(index=False),
        file_name="datapilot_quality_report.csv",
        mime="text/csv"
    )


# -----------------------------
# SQL EXPLORER TAB
# -----------------------------

with sql_tab:

    st.subheader("SQL Explorer")

    st.caption(
        "Explore your uploaded dataset using SQL. "
        "The table name is dataset."
    )

    query = st.text_area(
        "Write your SQL query",
        value="SELECT * FROM dataset LIMIT 10",
        height=120
    )

    if st.button("▶ Execute SQL", type="primary"):

        try:

            from src.sql_engine import run_query

            result = run_query(df, query)

            st.success(
                f"Query executed successfully. "
                f"{len(result)} rows returned."
            )

            st.dataframe(
                result,
                use_container_width=True
            )

            st.download_button(
                "Download Query Results",
                data=result.to_csv(index=False),
                file_name="datapilot_query_results.csv",
                mime="text/csv"
            )

        except Exception as e:

            st.error(f"SQL execution failed: {e}")


# -----------------------------
# AI ANALYSIS TAB
# -----------------------------

with ai_tab:

    st.subheader("🤖 DataPilot AI Analysis")

    st.write(
        "Ask questions about your uploaded dataset "
        "and receive AI-powered insights using Gemini."
    )

    question = st.text_area(
        "Ask DataPilot AI",
        placeholder=(
            "Example: What are the data quality issues "
            "in this dataset?"
        ),
        height=120
    )

    if st.button("✨ Analyze Dataset", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner(
                    "DataPilot AI is analyzing your dataset..."
                ):

                    answer = analyze_dataset(
                        df=df,
                        profile=profile,
                        question=question
                    )

                st.success("Analysis completed!")

                st.subheader("AI Analysis Results")

                st.markdown(answer)

            except Exception as e:

                st.error(
                    f"AI analysis failed: {e}"
                )


# -----------------------------
# TRAINING DATA GENERATOR TAB
# -----------------------------

with training_tab:

    st.subheader("Training Data Generator")

    st.write(
        "Generate structured question-answer training examples "
        "from your uploaded dataset using Gemini AI."
    )

    num_examples = st.slider(
        "Number of training examples",
        min_value=1,
        max_value=20,
        value=5
    )

    if st.button(
        "Generate Training Data",
        type="primary"
    ):

        try:
            with st.spinner(
                "Gemini is generating training examples..."
            ):

                generated = generate_training_data(
                    df=df,
                    profile=profile,
                    num_examples=num_examples
                )

                st.session_state["generated_training_data"] = (
                    generated.model_dump()
                )

            st.success(
                f"Successfully generated "
                f"{len(generated.examples)} training examples!"
            )

        except Exception as e:
            st.error(f"Generation failed: {e}")

    # Display previously generated results
    generated_data = st.session_state.get(
        "generated_training_data"
    )

    if generated_data:

        examples = generated_data["examples"]

        st.markdown("---")
        st.subheader("Generated Training Examples")

        training_df = pd.DataFrame(examples)

        # Count verification statuses
        status_counts = training_df[
            "verification_status"
        ].value_counts()

        verified_count = int(
            status_counts.get("verified", 0)
        )

        unsupported_count = int(
            status_counts.get("unsupported", 0)
        )

        review_count = int(
            status_counts.get("needs_review", 0)
        )

        # Verification summary
        st.subheader("Verification Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Verified",
            verified_count
        )

        col2.metric(
            "Unsupported",
            unsupported_count
        )

        col3.metric(
            "Needs Review",
            review_count
        )

        # Display readable verification status
        display_df = training_df.copy()

        display_df["verification_status"] = (
            display_df["verification_status"].map({
                "verified": "Verified",
                "unsupported": "Unsupported",
                "needs_review": "Needs Review"
            }).fillna("Unknown")
        )

        st.subheader("Training Examples")

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # Detailed verification explanations
        st.subheader("Verification Details")

        for index, example in enumerate(examples):

            status = example.get(
                "verification_status",
                "needs_review"
            )

            details = example.get(
                "verification_details",
                "No verification details available."
            )

            if status == "verified":
                status_label = "Verified"

            elif status == "unsupported":
                status_label = "Unsupported"

            else:
                status_label = "Needs Review"

            with st.expander(
                f"Example {index + 1} — {status_label}"
            ):

                st.write(
                    "**Question:**",
                    example.get("question", "")
                )

                st.write(
                    "**Answer:**",
                    example.get("answer", "")
                )

                st.write(
                    "**Verification status:**",
                    status_label
                )

                st.write(
                    "**Verification details:**",
                    details
                )

        # JSON export
        json_data = json.dumps(
            generated_data,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            "Download Training Data (JSON)",
            data=json_data,
            file_name="datapilot_training_data.json",
            mime="application/json"
        )

        # CSV export
        csv_data = training_df.to_csv(index=False)

        st.download_button(
            "Download Training Data (CSV)",
            data=csv_data,
            file_name="datapilot_training_data.csv",
            mime="text/csv"
        )


    
            
            
 