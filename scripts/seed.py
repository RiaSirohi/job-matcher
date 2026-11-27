import json
from app.db import get_conn
from app.embeddings import embed_many

jobs = json.load(open("data/jobs.json"))


def job_text(j):
    return f"{j['title']} at {j['company']}. {j['description']} Skills: {', '.join(j['skills'])}"


vectors = embed_many([job_text(j) for j in jobs])  # one batch is much faster

with get_conn() as conn:
    conn.execute("TRUNCATE jobs RESTART IDENTITY CASCADE")  # safe to re-run
    for j, vec in zip(jobs, vectors):
        row = conn.execute(
            """INSERT INTO jobs (title, company, location, description, skills, min_experience_years)
               VALUES (%s, %s, %s, %s, %s, %s) RETURNING id""",
            (j["title"], j["company"], j["location"], j["description"],
             j["skills"], j["min_experience_years"]),
        ).fetchone()
        conn.execute(
            "INSERT INTO job_embeddings (job_id, embedding) VALUES (%s, %s)",
            (row["id"], vec),
        )

print(f"Seeded {len(jobs)} jobs")
