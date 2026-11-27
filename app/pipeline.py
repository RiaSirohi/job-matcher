from app.agent import _has_skill, _norm
from app.extract import extract_facts, to_filters
from app.schemas import Match, MatchResponse
from app.search import search_jobs


def match_resume(resume_text: str, top_k: int = 5) -> MatchResponse:
    facts = extract_facts(resume_text)
    filters = to_filters(facts)
    applied = dict(filters)
    if facts.get("failed"):
        applied["note"] = "constraint extraction failed; no filters applied"

    rows = search_jobs(resume_text, top_k=top_k, **filters)
    if len(rows) < 3 and ("max_experience" in filters or "min_experience" in filters):
        keep = {k: v for k, v in filters.items() if k == "location"}
        rows = search_jobs(resume_text, top_k=top_k, **keep)
        applied = {**keep, "note": "experience filter relaxed (fewer than 3 results)"}
    if not rows and filters:
        rows = search_jobs(resume_text, top_k=top_k)
        applied = {"note": "nothing matched the stated constraints; showing unfiltered results"}

    resume_norm = _norm(resume_text)
    matches = []
    for r in rows:
        matched = [s for s in r["skills"] if _has_skill(s, resume_norm)]
        missing = [s for s in r["skills"] if not _has_skill(s, resume_norm)]
        total = len(r["skills"]) or 1
        score = max(0.0, min(1.0, round(float(r["similarity"]), 2)))
        reasoning = (
            f"Semantic similarity {score:.2f}. Matches {len(matched)} of {total} listed skills"
            + (f" ({', '.join(matched)})" if matched else "")
            + (f"; missing: {', '.join(missing)}." if missing else ".")
        )
        matches.append(Match(
            job_id=r["id"], title=r["title"], company=r["company"], score=score,
            matched_skills=matched, missing_skills=missing, reasoning=reasoning,
        ))

    bits = []
    if facts.get("years_experience") is not None:
        bits.append(f"about {facts['years_experience']:g} years of relevant experience")
    if facts.get("location"):
        bits.append(f"restricted to {facts['location']}")
    summary = "Detected: " + (", ".join(bits) if bits else "no experience or location constraints") + "."

    return MatchResponse(candidate_summary=summary, matches=matches, applied_filters=applied)
