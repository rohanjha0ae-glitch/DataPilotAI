
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class TrainingExample(BaseModel):
    """Schema for one AI-generated training example."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        min_length=5,
        max_length=500,
        description="Question about the dataset"
    )

    answer: str = Field(
        min_length=2,
        max_length=2000,
        description="Answer grounded in dataset information"
    )

    category: Literal[
        "data_quality",
        "data_analysis",
        "data_summary",
        "recommendation"
    ]

    difficulty: Literal[
        "beginner",
        "intermediate",
        "advanced"
    ]

    verification_status: Literal[
        "verified",
        "unsupported",
        "needs_review"
    ] = "needs_review"

    verification_details: str = Field(
        default="Not yet verified.",
        max_length=1000,
        description="Explanation of the verification result"
    )


class TrainingDataset(BaseModel):
    """Schema for a collection of training examples."""

    model_config = ConfigDict(extra="forbid")

    examples: list[TrainingExample] = Field(
        min_length=1,
        max_length=100
    )

