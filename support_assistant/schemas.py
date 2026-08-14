"""
schemas.py
----------
Pydantic models: the FastAPI request/response contract and the structured
output schema enforced on every final answer.
"""
from typing import List
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    query: str


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
