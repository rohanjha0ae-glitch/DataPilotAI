
import os
import json
import time
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

from src.answer_verifier import (
    verify_dataset_statistics,
    verify_generated_answer,
)

load_dotenv()


def _get_gemini_config() -> tuple[str, str]:
    """Load Gemini API key and model from environment or Streamlit secrets."""
    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    if not api_key:
        try:
            import streamlit as st

            api_key = st.secrets.get("GEMINI_API_KEY")
            model = st.secrets.get("GEMINI_MODEL", model)
        except Exception:
            pass

    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError("GEMINI_API_KEY is missing from .env or Streamlit secrets.")

    return api_key, model


def _build_dataset_context(df: pd.DataFrame, profile: dict) -> dict:
    """Build verified, bounded dataset context for Gemini prompts."""
    verification = verify_dataset_statistics(df, profile)
    if not verification["verified"]:
        raise ValueError(
            "Dataset profile verification failed. "
            f"Mismatches: {verification['mismatches']}"
        )

    sample_rows = json.loads(
        df.head(5).to_json(
            orient="records",
            date_format="iso"
        )
    )

    return {
        "profile": profile,
        "verified_statistics": verification["actual_statistics"],
        "columns": df.columns.astype(str).tolist(),
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "sample_rows": sample_rows,
        "sample_rows_note": (
            "These are only the first five rows, "
            "not the complete dataset."
        ),
    }


def _generate_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    max_output_tokens: int = 1200,
    max_retries: int = 2,
    response_mime_type: str | None = None,
) -> str:
    """Call Gemini with basic retry handling for transient/rate-limit errors."""
    last_error: Exception | None = None
    config: dict = {
        "temperature": 0.2,
        "max_output_tokens": max_output_tokens,
    }
    if response_mime_type:
        config["response_mime_type"] = response_mime_type

    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            if not response.text:
                raise RuntimeError("Gemini returned an empty response.")
            return response.text
        except genai_errors.APIError as exc:
            last_error = exc
            is_retryable = getattr(exc, "code", None) in {429, 500, 503}
            if is_retryable and attempt < max_retries:
                time.sleep(2 ** attempt)
                continue
            if getattr(exc, "code", None) == 429:
                raise RuntimeError(
                    "Gemini API rate limit or quota exceeded. Please wait and try again."
                ) from exc
            if getattr(exc, "code", None) == 503:
                raise RuntimeError(
                    "Gemini service is temporarily busy (503). Please try again in a moment."
                ) from exc
            raise RuntimeError(f"Gemini API error: {exc}") from exc

    raise RuntimeError(f"Gemini API request failed: {last_error}")


def analyze_dataset(
    df: pd.DataFrame,
    profile: dict,
    question: str
) -> str:
    """Analyze a dataset using Gemini AI grounded in verified profile stats."""

    if df.empty:
        raise ValueError("Cannot analyze an empty dataset.")

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    api_key, model = _get_gemini_config()
    client = genai.Client(api_key=api_key)
    dataset_context = _build_dataset_context(df, profile)

    prompt = f"""
You are DataPilot AI, an intelligent data analysis assistant.

Analyze the supplied dataset information.

Rules:
1. Use only the information provided.
2. Treat verified_statistics as the source of truth for dataset-wide counts.
3. Never invent statistics or infer dataset-wide totals from sample_rows alone.
4. Clearly separate observed facts from suggestions.
5. Explain limitations when sample data is insufficient.
6. Give practical recommendations.
7. Use clear, beginner-friendly language.

DATASET INFORMATION:
{json.dumps(dataset_context, indent=2, default=str)}

USER QUESTION:
{question}

Provide a structured and useful answer.
"""

    return _generate_with_retry(client=client, model=model, prompt=prompt)


def analyze_dataset_with_verification(
    df: pd.DataFrame,
    profile: dict,
    question: str
) -> dict:
    """Analyze a dataset and check the AI answer against actual dataset stats."""
    answer = analyze_dataset(df=df, profile=profile, question=question)
    verification = verify_generated_answer(
        question=question,
        answer=answer,
        df=df,
    )
    return {
        "question": question,
        "answer": answer,
        "verification": verification,
    }


def generate_quality_recommendations(
    df: pd.DataFrame,
    profile: dict
) -> str:
    """Generate prioritized, dataset-grounded data-quality recommendations."""
    if df.empty:
        raise ValueError("Cannot generate recommendations for an empty dataset.")

    api_key, model = _get_gemini_config()
    client = genai.Client(api_key=api_key)
    dataset_context = _build_dataset_context(df, profile)

    prompt = f"""
You are DataPilot AI, a data-quality engineering assistant.

Review the verified dataset profile and sample rows to produce actionable data-quality recommendations.

Rules:
1. Base every cited number strictly on verified_statistics and profile.
2. Never invent statistics, correlations, or issues not supported by the input.
3. Organize your response into:
   - **Observed Data-Quality Findings** (strictly factual counts/types from the profile)
   - **Prioritized Recommendations** (High / Medium / Low priority fixes with concrete next steps)
   - **Suggested SQL Checks** (1-3 read-only DuckDB SELECT queries using table name `dataset` to inspect issues further)
4. Keep explanations clear and practical.

DATASET INFORMATION:
{json.dumps(dataset_context, indent=2, default=str)}
"""

    return _generate_with_retry(
        client=client,
        model=model,
        prompt=prompt,
        max_output_tokens=1500,
    )
