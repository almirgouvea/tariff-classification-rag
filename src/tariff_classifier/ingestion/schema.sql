-- Search index schema. Every statement is idempotent: apply_schema runs it before each build.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS rag;

-- One row per collection: a chunking strategy combined with an embedding model.
CREATE TABLE IF NOT EXISTS rag.collections (
    name text PRIMARY KEY,
    chunking text NOT NULL,
    embedding_model text NOT NULL,
    dimensions int NOT NULL,
    built_at timestamptz NOT NULL,
    inputs_sha256 text NOT NULL
);

CREATE TABLE IF NOT EXISTS rag.documents (
    id bigserial PRIMARY KEY,
    collection text NOT NULL REFERENCES rag.collections (name) ON DELETE CASCADE,
    source text NOT NULL CHECK (source IN ('ruling', 'hts')),
    ref text NOT NULL,
    ruling_date date,
    codes text[] NOT NULL,
    codes_current boolean NOT NULL,
    title text NOT NULL,
    url text,
    UNIQUE (collection, source, ref)
);

-- No vector index: a few thousand rows are searched exactly, which is both fast and exact.
-- The column has no fixed size so collections with different models can share the table.
CREATE TABLE IF NOT EXISTS rag.chunks (
    id bigserial PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES rag.documents (id) ON DELETE CASCADE,
    collection text NOT NULL,
    section text NOT NULL CHECK (section IN ('description', 'analysis', 'holding', 'hts_line', 'window')),
    position int NOT NULL,
    text text NOT NULL,
    tokens int NOT NULL,
    embedding vector NOT NULL
);

-- CREATE TABLE IF NOT EXISTS leaves an existing table as it was: bring the allowed sections up
-- to date (stage 6 added 'window').
ALTER TABLE rag.chunks DROP CONSTRAINT IF EXISTS chunks_section_check;
ALTER TABLE rag.chunks ADD CONSTRAINT chunks_section_check
    CHECK (section IN ('description', 'analysis', 'holding', 'hts_line', 'window'));

CREATE INDEX IF NOT EXISTS chunks_collection_idx ON rag.chunks (collection);

-- Full-text search (stage 7). Generated from the chunk text, so builds need no change and
-- existing rows are filled when the column is added. The english configuration stems words
-- ("chargers" -> "charger") and drops stopwords; rulings and HTS lines are in English.
ALTER TABLE rag.chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON rag.chunks USING gin (tsv);

-- Supabase exposes the anon and authenticated roles through its Data API. Nothing in rag is
-- meant for them, so take away whatever they were granted, now and for future tables.
DO $$
DECLARE
    r text;
BEGIN
    FOREACH r IN ARRAY ARRAY['anon', 'authenticated'] LOOP
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = r) THEN
            EXECUTE format('REVOKE ALL ON SCHEMA rag FROM %I', r);
            EXECUTE format('REVOKE ALL ON ALL TABLES IN SCHEMA rag FROM %I', r);
            EXECUTE format('REVOKE ALL ON ALL SEQUENCES IN SCHEMA rag FROM %I', r);
            EXECUTE format('ALTER DEFAULT PRIVILEGES IN SCHEMA rag REVOKE ALL ON TABLES FROM %I', r);
            EXECUTE format(
                'ALTER DEFAULT PRIVILEGES IN SCHEMA rag REVOKE ALL ON SEQUENCES FROM %I', r
            );
        END IF;
    END LOOP;
END
$$;
