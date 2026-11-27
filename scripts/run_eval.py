import argparse
import glob
import json
import time

from app.db import get_conn
from app.search import search_jobs

with get_conn() as _conn:
    JOBS = {r["id"]: r for r in _conn.execute(
        "SELECT id, title, location, min_experience_years FROM jobs").fetchall()}


def load_items():
    items = []
    for f in sorted(glob.glob("eval/set_*.json")):
        items += json.load(open(f))
    return items


def rank_baseline(resume):
    """No LLM: embed the whole resume and take the nearest jobs."""
    return [r["id"] for r in search_jobs(resume, top_k=8)]


def rank_agent(resume):
    from app.agent import run_agent
    return [m.job_id for m in run_agent(resume).matches]


def rank_pipeline(resume):
    from app.pipeline import match_resume
    return [m.job_id for m in match_resume(resume).matches]


def has_constraints(item):
    return any(k in item for k in ("max_job_years", "min_job_years", "location"))


def violations(ids, item):
    """Count recommended jobs that break the resume's stated constraints."""
    bad = 0
    for i in ids:
        job = JOBS.get(i)
        if job is None:
            continue
        yrs = job["min_experience_years"]
        if "max_job_years" in item and yrs > item["max_job_years"]:
            bad += 1
        elif "min_job_years" in item and yrs < item["min_job_years"]:
            bad += 1
        elif "location" in item and item["location"].lower() not in job["location"].lower():
            bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "agent", "pipeline"], required=True)
    ap.add_argument("--only", help="comma-separated 1-based resume numbers, e.g. 15,18,22")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("-k", type=int, default=3)
    args = ap.parse_args()

    items = load_items()
    idx = [int(x) for x in args.only.split(",")] if args.only else list(range(1, len(items) + 1))
    if args.limit:
        idx = idx[: args.limit]
    rank = {"baseline": rank_baseline, "agent": rank_agent, "pipeline": rank_pipeline}[args.mode]
    k = args.k

    hits = precs = mrrs = 0.0
    failed = c_resumes = c_total = c_bad = 0
    rows = []

    for i in idx:
        it = items[i - 1]
        relevant = set(it["relevant_titles"])
        start = time.time()
        try:
            ids = rank(it["resume_text"])
        except Exception as e:
            failed += 1
            print(f"[{i:2}] FAILED ({type(e).__name__}): {e}")
            rows.append({"n": i, "error": str(e)})
            continue
        titles = [JOBS[j]["title"] for j in ids]
        top_ids = ids[:k]
        top = titles[:k]
        hit = any(t in relevant for t in top)
        prec = sum(t in relevant for t in top) / k
        rr = next((1 / (j + 1) for j, t in enumerate(titles) if t in relevant), 0.0)
        hits += hit
        precs += prec
        mrrs += rr
        note = ""
        if has_constraints(it):
            bad = violations(top_ids, it)
            c_resumes += 1
            c_total += len(top_ids)
            c_bad += bad
            note = f"  violations: {bad}/{len(top_ids)}"
        shown = [f"{JOBS[j]['title']} ({JOBS[j]['location']}, {JOBS[j]['min_experience_years']}y)" for j in top_ids]
        print(f"[{i:2}] {'HIT ' if hit else 'MISS'} {time.time() - start:5.1f}s {shown}{note}")
        rows.append({"n": i, "top_ids": ids, "hit": hit})

    n = len(idx)
    print(f"\nmode={args.mode}  resumes={n}  failed={failed}")
    print(f"hit@{k}: {hits / n:.2f}   precision@{k}: {precs / n:.2f}   MRR: {mrrs / n:.2f}")
    if c_total:
        print(f"constraint violations@{k}: {c_bad}/{c_total} ({100 * c_bad / c_total:.0f}%) "
              f"across {c_resumes} constrained resumes")
    json.dump(rows, open(f"eval/results_{args.mode}.json", "w"), indent=2)


main()
