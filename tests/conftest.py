import os

# Safe defaults so the app modules can be imported without a .env file.
os.environ.setdefault("DATABASE_URL", "postgresql://localhost:5432/jobs")
os.environ.setdefault("LLM_BASE_URL", "http://localhost:11434/v1")
os.environ.setdefault("LLM_API_KEY", "test")
os.environ.setdefault("LLM_MODEL", "test-model")
