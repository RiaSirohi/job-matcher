import pytest
from pydantic import ValidationError

from app.schemas import Match, MatchResponse


def make_match(**overrides):
    base = dict(job_id=1, title="Data Analyst Intern", company="Acme", score=0.5,
                matched_skills=["Python"], missing_skills=["Excel"], reasoning="ok")
    base.update(overrides)
    return Match(**base)


def test_valid_match():
    assert make_match().score == 0.5


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_score_must_be_between_0_and_1(bad):
    with pytest.raises(ValidationError):
        make_match(score=bad)


def test_response_defaults():
    r = MatchResponse(matches=[])
    assert r.candidate_summary == ""
    assert r.applied_filters == {}


def test_response_rejects_more_than_10_matches():
    with pytest.raises(ValidationError):
        MatchResponse(matches=[make_match(job_id=i) for i in range(11)])
