-- Schema of the pgvector store. Every statement is idempotent: it runs on each start.
-- {dimension} is replaced with EMBEDDINGS_DIM before running.

CREATE EXTENSION IF NOT EXISTS vector;

-- Registry of ingested documents: one row per file, with its hash and header metadata.
CREATE TABLE IF NOT EXISTS documents (
    doc_id      text PRIMARY KEY,
    path        text NOT NULL,
    title       text NOT NULL,
    sha256      text NOT NULL,
    code        text,
    version     text,
    valid_from  date,
    valid_to    date,
    replaces    text,
    owner       text,
    updated_on  date,
    superseded  boolean NOT NULL DEFAULT false,
    status      text NOT NULL CHECK (status IN ('current', 'obsolete')),
    ingested_at timestamptz NOT NULL DEFAULT now()
);

-- Chunks with their embedding and a Spanish full-text vector computed by Postgres.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id     text PRIMARY KEY,
    doc_id       text NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index  integer NOT NULL,
    section_path text NOT NULL,
    page         integer,
    text         text NOT NULL,
    embedding    vector({dimension}) NOT NULL,
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('spanish', text)) STORED
);

CREATE INDEX IF NOT EXISTS chunks_doc_id_idx ON chunks (doc_id);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
