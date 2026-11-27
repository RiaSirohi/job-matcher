import ast
import re
import json
import os

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from app.schemas import MatchResponse
from app.search import search_jobs

load_dotenv()
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
MODEL = os.environ["LLM_MODEL"]
DEBUG = bool(os.getenv("AGENT_DEBUG"))

SYSTEM = """You are a job-matching agent. You are given a candidate's resume.
Work in this order, one stage at a time:
1. Identify the candidate's core skills, experience level, and target roles.
2. Call search_jobs with two different queries (for example one for the target role and
   one for the strongest skills). WAIT for the results before doing anything else.
   Use short, focused queries such as a role plus key skills. Omit optional
   arguments you do not need; never pass the text "null".
3. Read the results, then call submit_matches ALONE in a separate turn.
   Only recommend jobs that appeared in the results, use the job's "id" as job_id,
   and make "matches" a real JSON array (not a string). Return 3 to 5 matches, best first,
   and always include candidate_summary.
Base your reasoning only on what the resume says; never invent skills or experience.
If the resume states a location restriction, pass it as the location argument.
If the candidate is entry-level (a student, fresher, or career changer with about a year
of experience or less), pass max_experience=1. If the candidate is senior, put "senior"
in the query.
Do not answer in plain text; always finish with the submit_matches tool."""

SUBMIT_SCHEMA = {
    "type": "object",
    "properties": {
        "candidate_summary": {"type": "string"},
        "matches": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "job_id": {"type": "integer"},
                    "title": {"type": "string"},
                    "company": {"type": "string"},
                    "score": {"type": "number", "description": "Overall fit from 0 to 1"},
                    "matched_skills": {"type": "array", "items": {"type": "string"}},
                    "missing_skills": {"type": "array", "items": {"type": "string"}},
                    "reasoning": {"type": "string", "description": "1-2 sentences grounded in the resume"},
                },
                "required": ["job_id", "title", "company", "score",
                             "matched_skills", "missing_skills", "reasoning"],
            },
        },
    },
    "required": ["candidate_summary", "matches"],
}

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_jobs",
            "description": "Semantic search over job postings. Returns the closest jobs to the query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short search, e.g. 'junior data scientist python NLP'"},
                    "top_k": {"type": "integer"},
                    "location": {"type": "string", "description": "Optional city filter. Omit if not needed."},
                    "max_experience": {"type": "integer", "description": "Optional. Max years of experience the job may require."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_matches",
            "description": "Submit the final ranked matches. Call exactly once, alone, after reading search results.",
            "parameters": SUBMIT_SCHEMA,
        },
    },
]


def _fix_submission(args: dict) -> dict:
    """Repair common small-model mistakes: matches sent as a string, 'null' junk in skill lists."""
    m = args.get("matches")
    if isinstance(m, str):
        for loader in (json.loads, ast.literal_eval):
            try:
                args["matches"] = loader(m)
                break
            except Exception:
                continue
    if isinstance(args.get("matches"), list):
        for item in args["matches"]:
            if isinstance(item, dict):
                for key in ("matched_skills", "missing_skills"):
                    if isinstance(item.get(key), list):
                        item[key] = [x for x in item[key] if str(x).strip().lower() != "null"]
    return args


SKILL_ALIASES = {
    "machine learning": ["ml"],
    "nlp": ["natural language processing"],
    "natural language processing": ["nlp"],
    "scikit learn": ["sklearn"],
    "llm": ["large language model", "large language models", "llms"],
    "statistics": ["statistical"],
    "data visualization": ["visualization", "visualisation"],
    "visualization": ["data visualization", "visualisation"],
}


def _norm(text: str) -> str:
    """Lowercase and turn punctuation into spaces so 'time-series' == 'time series'."""
    return " " + re.sub(r"[^a-z0-9+#]+", " ", text.lower()).strip() + " "


def _has_skill(skill: str, norm_resume: str) -> bool:
    k = _norm(skill)
    return k in norm_resume or any(_norm(a) in norm_resume for a in SKILL_ALIASES.get(k.strip(), []))


def _ground(result, seen_jobs, resume_text):
    """Replace model-written facts with facts we can verify from the database and the resume."""
    resume = _norm(resume_text)
    for m in result.matches:
        job = seen_jobs[m.job_id]
        m.title, m.company = job["title"], job["company"]
        m.matched_skills = [x for x in job["skills"] if _has_skill(x, resume)]
        m.missing_skills = [x for x in job["skills"] if not _has_skill(x, resume)]
        total = len(job["skills"]) or 1
        overlap = len(m.matched_skills) / total
        # heuristic score: half semantic similarity, half skill overlap (not calibrated)
        m.score = max(0.0, min(1.0, round(0.5 * float(job["similarity"]) + 0.5 * overlap, 2)))
        m.reasoning = (
            f"Matches {len(m.matched_skills)} of {total} listed skills"
            + (f" ({', '.join(m.matched_skills)})" if m.matched_skills else "")
            + (f"; missing: {', '.join(m.missing_skills)}." if m.missing_skills else ".")
        )


def run_agent(resume_text: str, max_steps: int = 8) -> MatchResponse:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"<resume>\n{resume_text}\n</resume>\nFind the best matching jobs."},
    ]
    seen_ids: set[int] = set()
    seen_jobs: dict[int, dict] = {}

    for step in range(max_steps):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages,
            tools=TOOLS if step < max_steps - 2 else TOOLS[1:],  # last 2 steps: submit only
            tool_choice="auto", temperature=0.2,
        )
        msg = resp.choices[0].message
        if DEBUG:
            print(f"\n--- step {step} ---")
            print("text:", (msg.content or "")[:300])
            for tc in (msg.tool_calls or []):
                print("tool:", tc.function.name, (tc.function.arguments or "")[:300])

        assistant = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        messages.append(assistant)

        if not msg.tool_calls:
            messages.append({"role": "user",
                             "content": "Please call submit_matches with your final ranking."})
            continue

        has_search = any(tc.function.name == "search_jobs" for tc in msg.tool_calls)

        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = None

            if args is None:
                output = "Error: arguments were not valid JSON. Try again."
            elif name == "search_jobs":
                try:
                    rows = search_jobs(**args)
                    seen_ids.update(r["id"] for r in rows)
                    seen_jobs.update({r["id"]: r for r in rows})
                    output = json.dumps(rows, default=str)
                except Exception as e:
                    output = f"Error running search: {e}"
            elif name == "submit_matches":
                if has_search:
                    output = ("Not accepted: you searched in the same turn. Read the search "
                              "results first, then call submit_matches alone in your next turn.")
                elif not seen_ids:
                    output = "Not accepted: no jobs retrieved yet. Call search_jobs first."
                else:
                    try:
                        result = MatchResponse.model_validate(_fix_submission(args))
                    except ValidationError as e:
                        output = f"Invalid submission, fix and call submit_matches again: {e}"
                    else:
                        result.matches = [m for m in result.matches if m.job_id in seen_ids]
                        _ground(result, seen_jobs, resume_text)
                        result.matches.sort(key=lambda m: m.score, reverse=True)
                        return result
            else:
                output = f"Error: unknown tool {name}"

            if DEBUG:
                print("result:", output[:200])
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": output})

    raise RuntimeError("Agent did not finish within max_steps")
