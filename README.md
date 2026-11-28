# Job Matcher: semantic resume-to-job search with LLM-extracted constraints

A local prototype that takes resume text and returns ranked job matches as validated JSON, including matched and missing skills and the filters it applied.

**Status:** working prototype, runs locally, evaluated only on a synthetic dataset. It started as a tool-calling agent; the final design is a pipeline with one LLM call (see [Design history](#design-history)).

## How it works

1. **Extract constraints (one LLM call).** A local model reads the resume and returns JSON: years of relevant experience, and a location *only if* the candidate says they can work in one place only (remote-only counts). Anything unparseable falls back to "no constraints".
2. **Turn them into filters (plain code).** Heuristics chosen by the author, not learned: 1 year or less becomes "jobs needing at most 1 year"; 6 or more years becomes "jobs needing at least 3 years"; otherwise "at most years + 1". Locations are restricted to cities that exist in the database.
3. **Hybrid search.** The whole resume is embedded and compared against job embeddings by cosine distance in Postgres (pgvector, HNSW index), with the filters applied in SQL.
4. **Rank and explain (plain code).** Results are ordered by semantic similarity, which is also the reported `score` (not calibrated). Matched and missing skills come from a word-boundary match against the resume plus a small alias list; the reasoning text is a template.
5. **Fallbacks.** If fewer than 3 results survive the experience filter it is relaxed; if nothing survives, results are returned unfiltered. The response always says which filters were applied and why (`applied_filters`).

## Stack

- Python 3.13, FastAPI, Pydantic
- PostgreSQL 17 + pgvector (HNSW, cosine)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalized)
- Local LLM through Ollama's OpenAI-compatible API: `llama3.1:8b` (base of a custom `jobmatcher` model) The custom model sets a context window of 8192 tokens.
- No Docker (not built or tested yet)

## Setup (macOS, no Docker)

```bash
# Database
brew install postgresql@17 pgvector
brew services start postgresql@17
createdb jobs
psql jobs -f sql/schema.sql
```

If `CREATE EXTENSION vector` fails with "could not open extension control file", pgvector was not built for Postgres 17. Build it from source:

```bash
cd /tmp && git clone --branch v0.8.0 https://github.com/pgvector/pgvector.git && cd pgvector
make PG_CONFIG=/opt/homebrew/opt/postgresql@17/bin/pg_config
make install PG_CONFIG=/opt/homebrew/opt/postgresql@17/bin/pg_config
```

```bash
# Python environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Local LLM
brew install ollama && brew services start ollama
ollama pull llama3.1:8b          # or the model you actually used
printf 'FROM llama3.1:8b\nPARAMETER num_ctx 8192\n' > Modelfile
ollama create jobmatcher -f Modelfile
```

Create `.env`:

```
DATABASE_URL=postgresql://localhost:5432/jobs
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama
LLM_MODEL=jobmatcher
```

Generate and load the dataset (keep `data/jobs_base20.json` in the repo, the generator reads it):

```bash
python -m scripts.gen_jobs
python -m scripts.seed
```

## Run

```bash
uvicorn app.main:app --reload
```

```bash
curl -s -X POST http://127.0.0.1:8000/match \
  -H 'Content-Type: application/json' \
  -d '{"resume_text": "Recent M.Sc. Statistics graduate with no full-time work experience. Python, pandas, SQL. I live in Pune and want to stay in Pune."}' \
  | python -m json.tool
```

The response contains `candidate_summary`, `matches` (job id, title, company, score, matched skills, missing skills, reasoning) and `applied_filters`. Interactive docs: http://127.0.0.1:8000/docs

![Demo: a Pune-only fresher resume returns Pune jobs, with the detected filters shown](docs/demo.png)

## Tests

```bash
python -m pytest -q
```

The suite checks schemas, constraint extraction (with a fake LLM), the filter heuristics and fallbacks, skill matching, the API, and the SQL filters. The database tests need a seeded Postgres and skip themselves otherwise. They verify behaviour, not the quality of the matches; that is what the evaluation below is for.

## Evaluation

All numbers below come from a **synthetic** evaluation; read the limitations before quoting any of them.

**Setup.** 36 synthetic resumes in 5 sets (`eval/set_*.json`). Each lists the job titles counted as relevant. 19 of the resumes state a constraint (entry-level, senior, or a city/remote-only), recorded as `max_job_years`, `min_job_years` or `location`. Labels are at title level, so any posting with a relevant title counts.

**Metrics.** *hit@3*: share of resumes with at least one relevant title in the top 3. *precision@3*: relevant share of the top 3 (always divided by 3, so short lists are penalised). *MRR*: reciprocal rank of the first relevant title (plain search is scored on its top 8, the pipeline on its top 5). *Violations*: recommended jobs in the top 3 that break the resume's stated experience or location constraint, counted per job slot.

**Methods compared.** (1) plain semantic search on the whole resume; (2) rule-based filters, i.e. regexes for "fresher/student" and known city names, no LLM; (3) the v2 pipeline; (4) the v1 tool-calling agent (20-job dataset only).

### Current dataset: 100 jobs (20 hand-written + 80 generated from templates)

| Method | Failed runs | hit@3 | precision@3 | MRR |
|---|---|---|---|---|
| Plain search | 0 / 36 | 0.86 | 0.80 | 0.86 |
| v2 pipeline | 0 / 36 | 0.97 | 0.77 | 0.88 |

| Method | Constraint violations (19 constrained resumes, 57 slots) |
|---|---|
| Plain search | 25 / 57 (44%) |
| Rule-based filters | 7 / 57 (12%) |
| v2 pipeline | 0 / 57 (0%) |

The rules scored 0/15 and 0/18 on the first two groups of constrained resumes and 7/24 on the paraphrased group, which is where regexes break. The pipeline's 0 is partly by construction, since its filters implement the same constraints the metric checks; it mostly shows that the model read the constraints correctly.

**Relevance on the same 19 constrained resumes** (where the constraints matter):

| Method | hit@3 | precision@3 | MRR |
|---|---|---|---|
| Plain search | 0.79 (15 / 19) | 0.67 | 0.77 |
| Rule-based filters | ~0.95 | ~0.70 | ~0.87 |
| v2 pipeline | 0.95 (18 / 19) | 0.63 | 0.84 |

The rule-based row is a weighted average of per-group figures, so it is approximate. The pipeline filled all 57 slots, so its precision is not reduced by short lists.

### Earlier dataset: 20 hand-written jobs (not comparable to the table above)

| Method | Unusable runs | hit@3 | MRR | Violations | Time per resume |
|---|---|---|---|---|---|
| Plain search | 0 / 19 | 0.89 | 0.86 | 32 / 57 (56%) | ~0 s |
| Rule-based filters | 0 / 19 | 0.95 | 0.93 | 16 / 57 (28%) | ~0 s |
| v1 tool-calling agent | 3 / 19 | 0.84 | 0.71 | 8 / 41 (20%) | 42 to 334 s |
| v2 pipeline | 0 / 19 | 1.00 | 0.94 | 1 / 57 (2%) | ~1 s |

Averages are weighted from per-group figures and are approximate. The v1 agent's violation count covers fewer slots because it often returned short lists, and 3 runs produced nothing usable (2 crashes, 1 empty list).

### What the results support

- The pipeline never failed and never returned an empty list; the v1 agent did both.
- With stated location or experience constraints, plain search ignores them (44 to 56% of top-3 slots violated them). Applying them as filters removed almost all violations.
- On the 19 constrained resumes the pipeline found a relevant job in the top 3 for 18, plain search for 15. Of the three extra hits, two are location-restricted resumes where plain search returned jobs in other cities; the third (an entry-level NLP student) depends on a narrow label. Precision was slightly lower (0.63 against 0.67, about 2 slots out of 57) and MRR a little higher; with this sample size those two differences are within noise.
- Compared with the rule-based filters, relevance on those 19 resumes was roughly level (rules slightly ahead on precision and MRR, approximately), while violations were 0 against 7. The rules' violations came from the paraphrased resumes.
- On the 20-job set, the LLM step mattered mainly for constraints phrased in ways the regexes had not seen. On the 100-job set, rules and pipeline were closer on the groups whose wording the regexes were written for.

## Limitations

- **Synthetic data.** Postings of the same title share templated wording, companies are fictional, and there are only 100 postings and 6 locations. This tests the mechanics, not real-world job-ad diversity.
- **Not an independent test.** The author saw every evaluation resume while developing. The location aliases ("Bangalore", "work from home") were added after seeing the paraphrased set, and the 1 and 6 year thresholds are the author's own choices.
- **Resumes and labels were written with LLM assistance** by a single annotator, and the labels are narrow. For example, NLP Engineer postings were not counted relevant for an entry-level NLP student, and Junior Data Scientist was not counted for some junior analyst profiles. This depresses absolute hit and precision for every method, though not necessarily equally.
- **Small sample.** 36 resumes, one run each. The constraint-extraction step uses temperature 0 but is not guaranteed deterministic.
- **Literal skill matching.** A job skill of "visualization" is reported missing even if the resume mentions Power BI dashboards. Synonyms are covered only by a short alias list.
- **Whole-resume embedding.** The embedding model truncates long inputs (about 256 tokens), and mixed profiles can pull results toward the wrong role (a resume leading with a Flask app was matched to backend jobs).
- **Hard filters on thin data.** When few postings pass the filters, weak matches fill the list. There is no minimum-similarity cutoff.
- **Local model dependence.** All LLM results come from one small local model. Another model would need the evaluation re-run.
- Not built: authentication, rate limiting, Docker packaging. The automated tests cover code mechanics only (see Tests), not match quality.

## Design history

The first version was a tool-calling agent: the model called `search_jobs` and finished with a `submit_matches` tool whose arguments were the structured JSON. With a small local model it failed in repeatable ways, which each needed defensive code: the string `"null"` passed for optional arguments, submitting before reading any results, arrays sent as strings, and long loops that ended in the step limit. Titles, companies, skill lists, scores and reasoning were moved into code, because the model invented them. The remaining job of choosing jobs was still unreliable and slow.

Measured against simpler baselines, the useful part of the LLM turned out to be reading free-text constraints. v2 keeps only that (one short call) and does everything else in code. The v1 agent is kept in `app/agent.py` for comparison.

## Roadmap

- Independent test set: resumes written by someone else, with generous labels written before any run
- Minimum-similarity cutoff; synonym-aware skill matching
- Larger, real job data
- Docker packaging, tested before it is claimed
- Re-run the evaluation with a larger or hosted model
