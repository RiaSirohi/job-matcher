import types

import pytest

from app import extract
from app.extract import _parse_json, extract_facts, to_filters


@pytest.mark.parametrize("facts, expected", [
    ({"years_experience": 0}, {"max_experience": 1}),
    ({"years_experience": 1}, {"max_experience": 1}),
    ({"years_experience": 3}, {"max_experience": 4}),
    ({"years_experience": 6}, {"min_experience": 3}),
    ({"years_experience": 10}, {"min_experience": 3}),
    ({"years_experience": None}, {}),
    ({"years_experience": 0, "location": "Pune"}, {"max_experience": 1, "location": "Pune"}),
    ({"location": "Remote"}, {"location": "Remote"}),
])
def test_to_filters(facts, expected):
    assert to_filters(facts) == expected


def test_parse_json_ignores_surrounding_text():
    text = 'Sure! Here you go: {"years_experience": 2, "location": null} Hope that helps.'
    assert _parse_json(text) == {"years_experience": 2, "location": None}


def test_parse_json_without_braces_returns_empty():
    assert _parse_json("no json here") == {}


@pytest.fixture(autouse=True)
def fixed_locations(monkeypatch):
    monkeypatch.setattr(extract, "allowed_locations", lambda: ["Bengaluru", "Pune", "Remote"])


def patch_llm(monkeypatch, content=None, error=None):
    def create(**kwargs):
        if error:
            raise error
        msg = types.SimpleNamespace(content=content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])

    fake = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    monkeypatch.setattr(extract, "client", fake)


def test_location_alias_is_normalised(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": 3, "location": "Bangalore"}')
    assert extract_facts("resume") == {"years_experience": 3.0, "location": "Bengaluru", "failed": False}


def test_work_from_home_maps_to_remote(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": 1, "location": "work from home"}')
    assert extract_facts("resume")["location"] == "Remote"


def test_unknown_location_is_dropped(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": 0, "location": "Atlantis"}')
    assert extract_facts("resume")["location"] is None


def test_null_string_years_becomes_none(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": "null", "location": null}')
    assert extract_facts("resume")["years_experience"] is None


def test_negative_years_becomes_none(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": -2, "location": null}')
    assert extract_facts("resume")["years_experience"] is None


def test_llm_error_means_no_constraints(monkeypatch):
    patch_llm(monkeypatch, error=RuntimeError("model down"))
    assert extract_facts("resume") == {"years_experience": None, "location": None, "failed": True}


def test_broken_json_means_no_constraints(monkeypatch):
    patch_llm(monkeypatch, '{"years_experience": }')
    assert extract_facts("resume")["failed"] is True


def test_reply_without_json_means_no_constraints(monkeypatch):
    patch_llm(monkeypatch, "I cannot help with that")
    facts = extract_facts("resume")
    assert facts["years_experience"] is None and facts["location"] is None
