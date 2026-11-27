from app.db import get_conn
from app.embeddings import embed_one


def _clean(v):
    """Small models often send the string 'null' instead of omitting an argument."""
    if v is None:
        return None
    if isinstance(v, str) and v.strip().lower() in {"", "null", "none", "n/a", "any", "undefined"}:
        return None
    return v


def _to_int(v):
    v = _clean(v)
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def search_jobs(query: str, top_k: int = 10,
                location: str | None = None,
                max_experience: int | None = None,
                min_experience: int | None = None) -> list[dict]:
    location = _clean(location)
    location = None if location is None else str(location)
    max_experience = _to_int(max_experience)
    min_experience = _to_int(min_experience)
    try:
        top_k = max(1, min(int(top_k), 8))
    except (TypeError, ValueError):
        top_k = 5

    qvec = embed_one(query)
    sql = """
        SELECT j.id, j.title, j.company, j.location, j.skills,
               j.min_experience_years,
               left(j.description, 500) AS description,
               1 - (e.embedding <=> %s::vector) AS similarity
        FROM job_embeddings e
        JOIN jobs j ON j.id = e.job_id
        WHERE (%s::text IS NULL OR j.location ILIKE '%%' || %s || '%%')
          AND (%s::int IS NULL OR j.min_experience_years <= %s)
          AND (%s::int IS NULL OR j.min_experience_years >= %s)
        ORDER BY e.embedding <=> %s::vector
        LIMIT %s
    """
    params = (qvec, location, location, max_experience, max_experience,
              min_experience, min_experience, qvec, top_k)
    with get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
    for r in rows:
        r["similarity"] = round(float(r["similarity"]), 4)
    return rows
