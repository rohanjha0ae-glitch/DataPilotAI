
import os
import json
import pandas as pd

from dotenv import load_dotenv
from google import genai

load_dotenv()


def analyze_dataset(
    df: pd.DataFrame,
    profile: dict,
    question: str
) -> str:
    """Analyze a dataset using Gemini AI."""

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv(
        "GEMINI_MODEL",
        "gemini-3.5-flash-lite"
    )

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing from .env"
        )

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    client = genai.Client(api_key=api_key)

    # Send only a small sample, not the entire dataset
    sample_rows = json.loads(
        df.head(5).to_json(
            orient="records",
            date_format="iso"
        )
    )

    dataset_context = {
        "profile": profile,
        "columns": df.columns.astype(str).tolist(),
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "sample_rows": sample_rows
    }

    prompt = f"""
You are DataPilot AI, an intelligent data analysis assistant.

Analyze the supplied dataset information.

Rules:
1. Use only the information provided.
2. Never invent statistics.
3. Clearly separate observed facts from suggestions.
4. Explain limitations when sample data is insufficient.
5. Give practical recommendations.
6. Use clear, beginner-friendly language.

DATASET INFORMATION:
{json.dumps(dataset_context, indent=2, default=str)}

USER QUESTION:
{question}

Provide a structured and useful answer.
"""

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "temperature": 0.2,
            "max_output_tokens": 1200
        }
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    return response.text
