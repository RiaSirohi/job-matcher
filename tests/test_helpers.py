import pytest

from app.agent import _has_skill, _norm
from app.search import _clean, _to_int


def has(skill, resume):
    return _has_skill(skill, _norm(resume))


def test_hyphen_and_space_are_equivalent():
    assert has("time series", "Built time-series models")


def test_hyphenated_skill_name():
    assert has("scikit-learn", "pandas and scikit-learn")


def test_abbreviation_alias():
    assert has("machine learning", "Projects in ML and NLP")


def test_nlp_alias():
    assert has("NLP", "A natural language processing project")


def test_whole_word_only():
    assert not has("SQL", "Used MySQL daily")


def test_known_limit_power_bi_is_not_counted_as_visualization():
    # Documents a known limitation: matching is literal plus a short alias list.
    assert not has("visualization", "Built Power BI dashboards")


@pytest.mark.parametrize("value", [None, "", "null", "NULL", " none ", "N/A", "any"])
def test_clean_treats_junk_as_missing(value):
    assert _clean(value) is None


def test_clean_keeps_real_values():
    assert _clean("Pune") == "Pune"
    assert _clean(2) == 2


@pytest.mark.parametrize("value, expected", [("3", 3), (4, 4), ("abc", None), ("null", None), (None, None)])
def test_to_int(value, expected):
    assert _to_int(value) == expected
