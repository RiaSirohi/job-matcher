CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    company TEXT NOT NULL,
    location TEXT,
    description TEXT NOT NULL,
    skills TEXT[] NOT NULL DEFAULT '{}',
    min_experience_years INT NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS job_embeddings (
    job_id INT PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    embedding vector(384) NOT NULL
);

CREATE INDEX IF NOT EXISTS job_embeddings_hnsw
    ON job_embeddings USING hnsw (embedding vector_cosine_ops);
