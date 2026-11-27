import json
import os
import re
from functools import lru_cache

from dotenv import load_dotenv
from openai import OpenAI

from app.db import get_conn

load_dotenv()
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODEL = os.environ["LLM_MODEL"]

PROMPT = """Read the resume and extract two facts. Reply with ONLY a JSON object, no other text:
{"years_experience": <number or null>, "location": <string or null>}

- years_experience: years of professional experience relevant to the roles the person is
  seeking. Use 0 for students, fresh graduates, and anyone with no professional experience.
  Experience in an unrelated field does not count. Use null if it cannot be determined.
- location: set this only if the person says they can work only in one place, or want to
  stay in one place (this includes remote-only). Choose from: {locations}.
  A city where the person merely lives or studied, with no restriction, is null."""

LOCATION_ALIASES = {"bangalore": "Bengaluru", "work from home": "Remote", "wfh": "Remote"}


@lru_cache(maxsize=1)
def allowed_locations() -> list[str]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT location FROM jobs WHERE location IS NOT NULL ORDER BY 1"
        ).fetchall()
    return [r["location"] for r in rows]


def _parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}


def extract_facts(resume_text: str) -> dict:
    locs = allowed_locations()
    try:
        resp = client.chat.completions.create(
            model=MODEL, temperature=0,
            messages=[
                {"role": "system", "content": PROMPT.replace("{locations}", ", ".join(locs))},
                {"role": "user", "content": resume_text},
            ],
        )
        data = _parse_json(resp.choices[0].message.content or "")
    except Exception:
        return {"years_experience": None, "location": None, "failed": True}

    years = data.get("years_experience")
    try:
        years = None if years in (None, "", "null") else float(years)
    except (TypeError, ValueError):
        years = None
    if years is not None and years < 0:
        years = None

    loc = data.get("location")
    if isinstance(loc, str):
        loc = LOCATION_ALIASES.get(loc.strip().lower(), loc.strip())
    loc = next((l for l in locs if isinstance(loc, str) and l.lower() == loc.lower()), None)
    return {"years_experience": years, "location": loc, "failed": False}


def to_filters(facts: dict) -> dict:
    """Heuristics chosen by me, not learned: <=1 yr -> jobs needing <=1 yr; >=6 yrs -> jobs needing >=3."""
    f = {}
    y = facts.get("years_experience")
    if y is not None:
        if y <= 1:
            f["max_experience"] = 1
        elif y >= 6:
            f["min_experience"] = 3
        else:
            f["max_experience"] = int(y) + 1
    if facts.get("location"):
        f["location"] = facts["location"]
    return f
