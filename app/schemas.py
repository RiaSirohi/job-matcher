from pydantic import BaseModel, Field


class Match(BaseModel):
    job_id: int
    title: str
    company: str
    score: float = Field(ge=0, le=1, description="Overall fit, 0 to 1")
    matched_skills: list[str]
    missing_skills: list[str]
    reasoning: str = Field(description="1-2 sentences, grounded in the resume")


class MatchResponse(BaseModel):
    candidate_summary: str = ""
    matches: list[Match] = Field(max_length=10)
    applied_filters: dict = Field(default_factory=dict)
