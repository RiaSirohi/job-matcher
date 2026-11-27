import json
import random
from collections import Counter

random.seed(7)

COMPANIES = [
    "Nimbus Analytics", "Orbit Retail", "StreamLine Systems", "Lexica AI", "CartWheel",
    "Finlytics", "SightLab", "Brightpath", "Deployly", "Pixelforge", "LaunchPad",
    "Cortex Labs", "AppNest", "Meridian Capital", "SkyBridge", "Terra Institute",
    "Pitchside Analytics", "TestForge", "Quantix", "Helio Health", "Kestrel Data",
    "Zenith Labs", "Bluepeak Systems", "Aurora Tech", "Mosaic Software", "Vantage Insights",
    "Ironleaf", "Cobalt Works", "Lumen Analytics", "Northwind Digital", "Tandem Cloud",
    "Paperplane", "Greenfield AI", "Redwood Labs", "Sparrow Systems", "Quillstack",
    "Harbor Health", "Ledgerline", "Fieldnote", "Orchard Retail",
]
LOCS = ["Pune", "Mumbai", "Bengaluru", "Noida", "Hyderabad", "Remote"]
LOC_WEIGHTS = [3, 3, 3, 2, 2, 2]

SUFFIXES = [
    "You will work in a small, collaborative team.",
    "The role includes regular code and design reviews.",
    "We value clear communication and curiosity.",
    "You will present your work to non-technical stakeholders.",
    "Mentorship and learning budgets are provided.",
    "The team ships in short iterations with frequent feedback.",
]

# (title, possible min-experience years, core skills, optional skills, two description variants)
ARCHETYPES = [
    ("Machine Learning Engineer", [1, 2, 3], ["Python", "PyTorch", "scikit-learn", "AWS", "SQL"], ["Docker", "MLflow", "Spark"],
     ["Build and deploy machine learning models for forecasting and personalization, and serve them through APIs.",
      "Train, evaluate and productionize ML models, working closely with data engineers and product teams."]),
    ("Junior Data Scientist", [0, 1], ["Python", "pandas", "statistics", "scikit-learn", "SQL"], ["Tableau", "Excel", "A/B testing"],
     ["Analyse customer data, build churn and recommendation models, and present findings to business teams.",
      "Support senior scientists with data cleaning, feature engineering and model prototyping."]),
    ("Data Engineer", [1, 2, 3, 4], ["Python", "Spark", "Airflow", "SQL", "ETL"], ["AWS", "Kafka", "dbt"],
     ["Design and maintain ETL pipelines that move data from APIs and databases into a warehouse.",
      "Build reliable batch and streaming data pipelines and keep them monitored and cost-efficient."]),
    ("NLP Engineer", [1, 2, 3], ["Python", "NLP", "Hugging Face", "PyTorch", "transformers"], ["spaCy", "LLM", "Docker"],
     ["Fine-tune and evaluate language models for text classification and entity extraction.",
      "Build search and summarisation features on top of transformer models and measure their quality."]),
    ("Backend Developer", [0, 1, 2, 3], ["Python", "FastAPI", "PostgreSQL", "REST", "Docker"], ["Redis", "AWS", "Kubernetes"],
     ["Build REST APIs and background services for a growing platform, with tests and code reviews.",
      "Design database schemas and APIs in Python and keep services fast, secure and well monitored."]),
    ("Business Intelligence Analyst", [0, 1, 2, 3], ["SQL", "Power BI", "Tableau", "Excel", "reporting"], ["Python", "data modeling", "DAX"],
     ["Build dashboards, write complex SQL queries and turn raw data into weekly reports for leadership.",
      "Own reporting for a business unit and help teams define metrics and trust their numbers."]),
    ("Computer Vision Engineer", [1, 2, 3], ["Python", "OpenCV", "PyTorch", "deep learning", "computer vision"], ["TensorRT", "Docker", "C++"],
     ["Develop object detection and segmentation models for industrial inspection and optimise them for edge devices.",
      "Train and evaluate deep learning models on image and video data and deploy them to production."]),
    ("Data Analyst Intern", [0], ["Python", "SQL", "Excel", "pandas", "visualization"], ["Tableau", "Power BI", "statistics"],
     ["Support the analytics team with data cleaning, exploratory analysis and simple dashboards.",
      "Learn on the job by answering business questions with SQL and Python under mentor guidance."]),
    ("MLOps Engineer", [2, 3, 4], ["Docker", "Kubernetes", "CI/CD", "Python", "MLflow"], ["AWS", "Terraform", "Airflow"],
     ["Automate training and deployment pipelines for ML models and monitor them in production.",
      "Build the platform that lets data scientists ship models safely, with CI/CD and observability."]),
    ("Frontend Developer", [0, 1, 2, 3], ["React", "TypeScript", "JavaScript", "CSS", "HTML"], ["Next.js", "Jest", "accessibility"],
     ["Build responsive web interfaces with React, work closely with designers and improve page performance.",
      "Turn designs into accessible, well-tested user interfaces and maintain a shared component library."]),
    ("Full Stack Developer", [1, 2, 3, 4], ["React", "Node.js", "MongoDB", "JavaScript", "REST"], ["TypeScript", "Docker", "AWS"],
     ["Own features end to end across a React frontend and a Node.js backend with a document database.",
      "Ship product features quickly across the stack in a small startup team."]),
    ("Generative AI Engineer", [0, 1, 2, 3], ["Python", "LLM", "RAG", "vector databases", "prompt engineering"], ["LangChain", "FastAPI", "evaluation"],
     ["Build LLM applications with retrieval-augmented generation, vector databases and tool-calling agents.",
      "Design prompts and evaluation sets, reduce hallucinations and ship AI features to real users."]),
    ("Flutter Mobile Developer", [0, 1, 2, 3], ["Flutter", "Dart", "Firebase", "REST", "mobile"], ["Provider", "CI/CD", "Figma"],
     ["Build cross-platform mobile apps in Flutter and Dart, integrate REST APIs and publish to the app stores.",
      "Develop and maintain a consumer mobile app, with a focus on smooth animations and offline support."]),
    ("Quantitative Analyst", [1, 2, 3, 4], ["Python", "statistics", "time series", "mathematics", "NumPy"], ["SQL", "C++", "risk modelling"],
     ["Build statistical and time-series models for risk and trading research.",
      "Research and backtest quantitative strategies and communicate results to portfolio managers."]),
    ("Cloud DevOps Engineer", [2, 3, 4, 5], ["AWS", "Terraform", "CI/CD", "Linux", "Docker"], ["Kubernetes", "Prometheus", "Python"],
     ["Manage cloud infrastructure with Terraform, build CI/CD pipelines and keep services secure and observable.",
      "Improve reliability and cost efficiency of cloud workloads and lead incident reviews."]),
    ("Research Associate, Climate Analytics", [0, 1, 2], ["Python", "machine learning", "time series", "geospatial", "data analysis"], ["xarray", "GIS", "statistics"],
     ["Apply machine learning to weather and rainfall data for forecasting and early-warning systems.",
      "Work with satellite and time-series datasets to model climate risk and publish findings."]),
    ("Sports Data Analyst", [0, 1, 2, 3], ["Python", "pandas", "data visualization", "sports analytics", "SQL"], ["Tableau", "statistics", "machine learning"],
     ["Analyse tracking and event data from football matches to measure possession, pressing and player movement.",
      "Build visual reports and models that help coaches and scouts make decisions from match data."]),
    ("QA Automation Engineer", [0, 1, 2, 3], ["Python", "Selenium", "pytest", "CI/CD", "testing"], ["Docker", "Postman", "JMeter"],
     ["Write automated test suites, integrate them into CI and help developers catch bugs early.",
      "Own the test strategy for a product area, from API checks to end-to-end browser tests."]),
    ("Senior Data Scientist", [4, 5, 6, 7], ["Python", "machine learning", "statistics", "experimentation", "leadership"], ["SQL", "causal inference", "Spark"],
     ["Lead modelling projects from problem framing to production and mentor junior scientists.",
      "Design experiments, set the modelling roadmap and communicate results to executives."]),
    ("AI Product Analyst", [0, 1, 2, 3], ["SQL", "Python", "product analytics", "A/B testing", "metrics"], ["Tableau", "Amplitude", "statistics"],
     ["Define metrics for AI-powered features, analyse user behaviour and work with engineers to improve quality.",
      "Run experiments on product changes and turn usage data into recommendations for the roadmap."]),
]


def exp_note(y):
    if y == 0:
        return "Freshers and final-year graduates are welcome."
    if y >= 4:
        return "Prior experience owning projects end to end is expected."
    return f"Around {y} year{'s' if y > 1 else ''} of relevant experience is preferred."


base = json.load(open("data/jobs_base20.json"))
used = {(j["title"], j["company"]) for j in base}
extra = []

for title, exps, core, optional, descs in ARCHETYPES:
    made = 0
    while made < 4:
        company = random.choice(COMPANIES)
        if (title, company) in used:
            continue
        used.add((title, company))
        years = random.choice(exps)
        skills = list(core)
        if random.random() < 0.3:
            skills.pop(random.randrange(len(skills)))
        if random.random() < 0.5:
            skills.append(random.choice(optional))
        extra.append({
            "title": title,
            "company": company,
            "location": random.choices(LOCS, LOC_WEIGHTS)[0],
            "description": f"{random.choice(descs)} {exp_note(years)} {random.choice(SUFFIXES)}",
            "skills": skills,
            "min_experience_years": years,
        })
        made += 1

jobs = base + extra
json.dump(jobs, open("data/jobs.json", "w"), indent=1)
print(len(jobs), "jobs written to data/jobs.json")
print("by location:", dict(Counter(j["location"] for j in jobs)))
print("min experience <= 1:", sum(j["min_experience_years"] <= 1 for j in jobs),
      "| >= 3:", sum(j["min_experience_years"] >= 3 for j in jobs))
