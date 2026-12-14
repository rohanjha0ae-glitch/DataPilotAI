
import duckdb
import pandas as pd


def run_query(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """
    Results are limited to 1,000 rows.
    """

    if not query or not query.strip():
        raise ValueError("Please enter a SQL query.")

    con = duckdb.connect(
        database=":memory:",
        config={"enable_external_access": "false"}
    )

    try:
        con.register("dataset", df)

        statements = duckdb.extract_statements(query)

        if len(statements) != 1:
            raise ValueError("Please enter exactly one SQL statement.")

        if statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only SELECT queries are allowed.")

        # Limit the amount of data returned to the application.
        # Add a newline before ')' so trailing '--' comments do not break wrapping.
        clean_query = query.rstrip().rstrip(";")
        safe_query = f"""
            SELECT *
            FROM ({clean_query}
            ) AS query_result
            LIMIT 1000
        """

        result = con.execute(safe_query).fetchdf()

        return result

    finally:
        con.close()
