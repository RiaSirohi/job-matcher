import glob
import json
import re

from app.search import search_jobs

from app.db import get_conn

with get_conn() as _conn:
    JOBS = {r["id"]: r for r in _conn.execute(
        "SELECT id, title, location, min_experience_years FROM jobs").fetchall()}
CITIES = ["mumbai", "pune", "bengaluru", "noida", "hyderabad", "remote"]
ENTRY = re.compile(
    r"\b(fresher|fresh graduate|recent [\w.\s]{0,25}graduate|no (professional |work )?experience"
    r"|final[- ](year|semester)|first (job|role)|student)\b"
)

items = []
for f in sorted(glob.glob("eval/set_*.json")):
    items += json.load(open(f))


def extract_filters(resume):
    r = resume.lower()
    out = {}
    if ENTRY.search(r):
        out["max_experience"] = 1
    for c in CITIES:
        if re.search(rf"\b{c}\b", r):
            out["location"] = c.title()
            break
    return out


def violations(titles, item):
    bad = 0
    for t in titles:
        job = JOBS.get(t)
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


def evaluate(idx, use_filters):
    hits = precs = mrrs = 0.0
    bad = tot = 0
    for i in idx:
        it = items[i - 1]
        filt = extract_filters(it["resume_text"]) if use_filters else {}
        rows = search_jobs(it["resume_text"], top_k=8, **filt)
        ids = [r["id"] for r in rows]
        titles = [r["title"] for r in rows]
        rel = set(it["relevant_titles"])
        top = titles[:3]
        hits += any(t in rel for t in top)
        precs += sum(t in rel for t in top) / 3
        mrrs += next((1 / (j + 1) for j, t in enumerate(titles) if t in rel), 0.0)
        if any(k in it for k in ("max_job_years", "min_job_years", "location")):
            bad += violations(ids[:3], it)
            tot += len(top)
    n = len(idx)
    return hits / n, precs / n, mrrs / n, bad, tot


groups = {"tuned five": [1, 15, 16, 18, 22], "held-out six": [23, 24, 25, 26, 27, 28], "paraphrased eight": [29, 30, 31, 32, 33, 34, 35, 36]}
for name, idx in groups.items():
    for label, flag in (("no filters (baseline check)", False), ("rule-based filters", True)):
        h, p, m, bad, tot = evaluate(idx, flag)
        print(f"{name:13} | {label:27} | hit@3 {h:.2f}  P@3 {p:.2f}  MRR {m:.2f}  violations {bad}/{tot}")
