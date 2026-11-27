import pytest

from app.db import get_conn
from app.search import search_jobs


@pytest.fixture(scope="module", autouse=True)
def require_seeded_db():
    try:
        with get_conn() as conn:
            n = conn.execute("SELECT count(*) AS n FROM job_embeddings").fetchone()["n"]
    except Exception as e:
        pytest.skip(f"database not available: {e}")
    if n == 0:
        pytest.skip("database is empty; run python -m scripts.seed")


def test_top_k_is_capped_at_8():
    assert len(search_jobs("python developer", top_k=100)) <= 8


def test_location_filter():
    rows = search_jobs("python developer", location="Pune")
    assert rows and all("pune" in r["location"].lower() for r in rows)


def test_max_experience_filter():
    rows = search_jobs("python developer", max_experience=0)
    assert rows and all(r["min_experience_years"] == 0 for r in rows)


def test_min_experience_filter():
    rows = search_jobs("python developer", min_experience=3)
    assert rows and all(r["min_experience_years"] >= 3 for r in rows)


def test_null_strings_mean_no_filter():
    assert search_jobs("python developer", location="null", max_experience="null")
