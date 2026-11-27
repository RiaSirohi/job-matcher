from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.pipeline import match_resume
from app.schemas import MatchResponse

app = FastAPI(title="Job-Matching Pipeline")


class MatchRequest(BaseModel):
    resume_text: str = Field(min_length=50, max_length=20000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/match", response_model=MatchResponse)
def match(req: MatchRequest):
    return match_resume(req.resume_text)
