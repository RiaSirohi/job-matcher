from app import pipeline


def rows(n):
    return [{"id": i, "title": f"Job {i}", "company": "Acme", "location": "Pune",
             "skills": ["Python", "SQL"], "min_experience_years": 0,
             "description": "", "similarity": 0.5} for i in range(1, n + 1)]


class FakeSearch:
    """Records every call and returns canned rows chosen by a rule."""

    def __init__(self, rule):
        self.rule = rule
        self.calls = []

    def __call__(self, query, top_k=5, **filters):
        self.calls.append(filters)
        return self.rule(filters)


def run(monkeypatch, facts, rule, resume="I know Python."):
    fake = FakeSearch(rule)
    monkeypatch.setattr(pipeline, "extract_facts", lambda text: facts)
    monkeypatch.setattr(pipeline, "search_jobs", fake)
    return pipeline.match_resume(resume), fake


def test_filters_are_applied_and_reported(monkeypatch):
    facts = {"years_experience": 0, "location": "Pune", "failed": False}
    result, fake = run(monkeypatch, facts, lambda f: rows(3))
    assert fake.calls == [{"max_experience": 1, "location": "Pune"}]
    assert result.applied_filters == {"max_experience": 1, "location": "Pune"}
    assert "Pune" in result.candidate_summary
    assert len(result.matches) == 3


def test_experience_filter_is_relaxed_when_too_few_results(monkeypatch):
    facts = {"years_experience": 0, "location": "Pune", "failed": False}
    result, fake = run(monkeypatch, facts, lambda f: rows(2) if "max_experience" in f else rows(4))
    assert fake.calls[1] == {"location": "Pune"}
    assert "relaxed" in result.applied_filters["note"]
    assert result.applied_filters["location"] == "Pune"
    assert len(result.matches) == 4


def test_unfiltered_fallback_when_nothing_matches(monkeypatch):
    facts = {"years_experience": None, "location": "Pune", "failed": False}
    result, fake = run(monkeypatch, facts, lambda f: [] if f else rows(3))
    assert fake.calls == [{"location": "Pune"}, {}]
    assert "unfiltered" in result.applied_filters["note"]
    assert len(result.matches) == 3


def test_extraction_failure_runs_unfiltered_and_says_so(monkeypatch):
    facts = {"years_experience": None, "location": None, "failed": True}
    result, fake = run(monkeypatch, facts, lambda f: rows(3))
    assert fake.calls == [{}]
    assert "failed" in result.applied_filters["note"]


def test_skill_gap_and_score_are_computed_in_code(monkeypatch):
    facts = {"years_experience": None, "location": None, "failed": False}
    data = rows(1)
    data[0]["similarity"] = -0.2  # a negative similarity must not break the score bounds
    result, _ = run(monkeypatch, facts, lambda f: data, resume="I know Python.")
    m = result.matches[0]
    assert m.matched_skills == ["Python"]
    assert m.missing_skills == ["SQL"]
    assert m.score == 0.0
