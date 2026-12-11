"""
LLM-as-a-judge: the prompt and the result schema.
"""

from typing import Optional

from pydantic import BaseModel, Field

DEFAULT_JUDGE_RUBRIC: str = "Evaluate based on accuracy, clarity, and adherence to the prompt."
JUDGE_PROMPT_TEMPLATE: str = (
    "You are an impartial judge evaluating the quality of an AI-generated response.\n"
    "[Original Prompt]: {input_prompt}\n"
    "[AI Generated Response]: {generated_output}\n"
    "[Evaluation Rubric]: {rubric}\n"
    "Provide a score from 1-10, your reasoning, and any suggestions for improvement."
)


class JudgeResult(BaseModel):
    score: int = Field(..., description="A score from 1 to 10 evaluating the response quality.")
    reasoning: str = Field(..., description="Detailed explanation for the assigned score.")
    improvements: Optional[str] = Field(None, description="Suggestions for improving the response.")
