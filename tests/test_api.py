from fastapi.testclient import TestClient

from app import main
from app.schemas import Match, MatchResponse

client = TestClient(main.app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_short_resume_is_rejected():
    r = client.post("/match", json={"resume_text": "too short"})
    assert r.status_code == 422


def test_match_returns_the_pipeline_result(monkeypatch):
    fake = MatchResponse(
        candidate_summary="Detected: no experience or location constraints.",
        matches=[Match(job_id=1, title="Data Analyst Intern", company="Acme", score=0.6,
                       matched_skills=["Python"], missing_skills=[], reasoning="ok")],
        applied_filters={},
    )
    monkeypatch.setattr(main, "match_resume", lambda text: fake)
    r = client.post("/match", json={"resume_text": "x" * 60})
    assert r.status_code == 200
    body = r.json()
    assert body["matches"][0]["title"] == "Data Analyst Intern"
    assert body["applied_filters"] == {}
