
import re
import pandas as pd


def verify_dataset_statistics(
    df: pd.DataFrame,
    profile: dict
) -> dict:
    """Compare profiler statistics with independently calculated values."""

    actual = {
        "totalrows": int(len(df)),
        "totalcolumns": int(len(df.columns)),
        "duplicaterows": int(df.duplicated().sum()),
        "totalmissingcells": int(df.isnull().sum().sum()),
    }

    for column in df.columns:
        actual[f"missingcount:{column}"] = int(
            df[column].isnull().sum()
        )
        actual[f"uniquecount:{column}"] = int(
            df[column].nunique()
        )

    expected = {
        "totalrows": profile.get("totalrows"),
        "totalcolumns": profile.get("totalcolumns"),
        "duplicaterows": profile.get("duplicaterows"),
        "totalmissingcells": profile.get("totalmissingcells"),
    }

    for column_info in profile.get("columns", []):
        column = column_info["column"]
        expected[f"missingcount:{column}"] = column_info.get(
            "missingcount"
        )
        expected[f"uniquecount:{column}"] = column_info.get(
            "uniquecount"
        )

    mismatches = {}

    for key, actual_value in actual.items():
        expected_value = expected.get(key)

        if expected_value != actual_value:
            mismatches[key] = {
                "expected": expected_value,
                "actual": actual_value,
            }

    return {
        "verified": len(mismatches) == 0,
        "actual_statistics": actual,
        "mismatches": mismatches,
    }


def verify_generated_answer(
    question: str,
    answer: str,
    df: pd.DataFrame
) -> dict:
    """
    Conservatively verify simple dataset-statistics answers.
    Ambiguous or unsupported claims require manual review.
    """

    if df.empty:
        return {
            "status": "needs_review",
            "details": "The dataset is empty."
        }

    q = question.lower()
    a = answer.lower()

    unsupported_topics = [
        "recommend",
        "recommended",
        "recommendation",
        "strategy",
        "imputation",
        "removal",
        "remove the row",
        "drop the row",
        "what should",
        "should be done",
        "should be taken",
        "what action",
        "data type",
        "dtype",
        "what type",
    ]

    if any(topic in q for topic in unsupported_topics):
        return {
            "status": "needs_review",
            "details": "This question requires reasoning that the current verifier cannot independently validate."
        }

    def result(status, details):
        return {
            "status": status,
            "details": details
        }

    def extract_numbers(text):
        matches = re.findall(
            r"(?<![\w.])\d[\d,]*(?:\.\d+)?\s*%?",
            text
        )
        return [
            float(
                match.replace(",", "")
                .replace("%", "")
                .strip()
            )
            for match in matches
        ]

    # Identify supported question types.
    checks = []

    if "unique" in q or "distinct" in q:
        all_columns = any(
            phrase in q
            for phrase in ["all columns", "each column", "every column"]
        )

        if all_columns:
            columns = list(df.columns)
        else:
            columns = [
                column for column in df.columns
                if re.search(
                    rf"(?<!\w){re.escape(str(column).lower())}(?!\w)",
                    q,
                )
            ]

        if not columns:
            return result(
                "needs_review",
                "Could not identify the requested column names."
            )

        # Require explicit column:value pairs in the answer.
        for column in columns:
            escaped = re.escape(str(column).lower())

            patterns = [
                rf"{escaped}\s*(?:has|contains|:|=)\s*([\d,]+)",
                rf"([\d,]+)\s*(?:unique|distinct)\s*(?:values\s*)?(?:in|for)\s*{escaped}",
            ]

            found = []

            for pattern in patterns:
                found.extend(re.findall(pattern, a))

            if len(found) != 1:
                return result(
                    "needs_review",
                    f"Could not reliably associate one unique count with column '{column}'."
                )

            actual = int(df[column].nunique())
            claimed = int(found[0].replace(",", ""))

            if claimed != actual:
                return result(
                    "unsupported",
                    f"Column '{column}' has {actual} unique values, but the answer claims {claimed}."
                )

        return result(
            "verified",
            "Each requested column's unique count was checked independently against the DataFrame."
        )

    indexed_checks = []

    if match := re.search(r"duplicate", q):
        indexed_checks.append(
            (match.start(), int(df.duplicated().sum()), "duplicate row count")
        )

    if match := re.search(r"missing", q):
        indexed_checks.append(
            (match.start(), int(df.isnull().sum().sum()), "total missing cells")
        )

    if match := re.search(r"(?:row|record)", q):
        indexed_checks.append(
            (match.start(), len(df), "total row count")
        )

    if (match := re.search(r"column", q)) and any(
        word in q for word in ["how many", "number", "total"]
    ):
        indexed_checks.append(
            (match.start(), len(df.columns), "total column count")
        )

    checks = [
        (value, description)
        for _, value, description in sorted(indexed_checks, key=lambda item: item[0])
    ]

    if not checks:
        return result(
            "needs_review",
            "The question does not match a supported verification pattern."
        )

    numbers = extract_numbers(answer)

    if len(numbers) != len(checks):
        return result(
            "needs_review",
            "The answer's numeric claims could not be reliably associated with the requested statistics."
        )

    # Only accept simple answers where the requested statistics
    # and answer numbers appear in the same order.
    for (expected, description), claimed in zip(checks, numbers):
        if abs(expected - claimed) >= 0.011:
            return result(
                "unsupported",
                f"The answer's value for {description} does not match the DataFrame. Expected {expected}, received {claimed}."
            )

    return result(
        "verified",
        "The supported numeric claims match independently calculated DataFrame statistics."
    )





