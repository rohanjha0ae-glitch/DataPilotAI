import streamlit as st
import pandas as pd

from src.profiler import profile_dataset

st.set_page_config(
    page_title="Datapilot AI",
    page_icon="🐦‍🔥",
    layout="wide",
)

st.title("🐦‍🔥 Datapilot AI")
st.caption("AI Powered Data Quality & Dataset Analysis tool")

st.markdown("---")


st.sidebar.header("dataset upload")

uploaded_file = st.sidebar.file_uploader(
    "upload your CSV dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("upload a CSV to get started.")
    
    st.markdown("""
    ### Welcome to Datapilot AI!
    This is a simple tool to help you analyze your datasets and get insights into the data quality 
    
    ***features:***
    - CSV dataset upload
    - Automated Data profiling
    - Missing value detection
    - Duplicate detection
    -sql exploration
    
    """)
    
    st.stop()
    
    
try:
    df = pd.read_csv(uploaded_file)
        
    if df.empty:
        st.warning("your CSV file contains no data.")
        st.stop()
        
except Exception as e:
    st.error(f"Could not read CSV file: {e}")
    st.stop()
    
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

overview_tab, preview_tab, quality_tab, sql_tab = st.tabs([
    "📊 Overview",
    "🔍 Data Preview",
    "🛡️ Quality Report",
    "💻 SQL Explorer"
])


# -----------------------------
# OVERVIEW TAB
# -----------------------------

with overview_tab:

    st.subheader("Dataset Summary")

    st.write(f"**Rows:** {df.shape[0]}")
    st.write(f"**Columns:** {df.shape[1]}")
    st.write(f"**Memory usage:** {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

    st.subheader("Column Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns.astype(str),
        "Data Type": df.dtypes.astype(str).values
    })

    st.dataframe(dtype_df, use_container_width=True)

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
        min_value=5,
        max_value=min(100, len(df)),
        value=min(20, len(df))
    )

    st.dataframe(
        df.head(preview_rows),
        use_container_width=True
    )

    st.caption(
        f"Showing {min(preview_rows, len(df))} of {len(df)} rows."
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
            # Import only when SQL execution is requested.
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
# FOOTER
# -----------------------------

st.markdown("---")

st.caption(
    "DataPilot AI | Built with Python, Pandas, DuckDB and Streamlit"
) 
    
            
            
 