from pydantic import BaseModel
from typing import Literal

class ResearchRequest(BaseModel):
    session_id: str
    query: str
    persona: Literal[
        "Junior Researcher",
        "Senior Scientist",
        "Internal Reviewer"
    ] ="Junior Researcher"

    deep_search: bool = False

class ResearchResponse(BaseModel):
    session_id: str
    query_type: str
    original_query: str
    rewritten_query: str
    deep_search_used: bool
    retrieval_attempts: int
    retrieval_sufficient: bool
    confidence_score: float
    used_chunks: list
    answer: str