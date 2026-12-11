-- Run once in the Supabase SQL editor (or `supabase db push` with the Supabase CLI).

create extension if not exists vector;

-- Source documents (근로기준법 articles, 고용노동부 FAQs)
create table if not exists documents (
    id          bigint generated always as identity primary key,
    title       text not null,
    source_url  text,
    lang        text not null default 'ko',
    created_at  timestamptz not null default now()
);

-- One row per chunk, per chunking method, per embedding model, so the 2x2 eval
-- grid lives in one table. Both models are stored at 1024 dimensions: bge-m3 is 1024
-- natively; request dimensions=1024 from the API embedding model.
create table if not exists chunks (
    id               bigint generated always as identity primary key,
    document_id      bigint not null references documents(id) on delete cascade,
    chunk_method     text not null,          -- 'fixed' | 'korean_sentence'
    embedding_model  text not null,          -- 'bge-m3' | 'api'
    article          text,                   -- e.g. '제60조', used for citations
    content          text not null,
    embedding        vector(1024) not null
);

create index if not exists chunks_embedding_idx
    on chunks using hnsw (embedding vector_cosine_ops);
create index if not exists chunks_run_idx on chunks (chunk_method, embedding_model);

-- Every question answered: speed and cost per question
create table if not exists query_logs (
    id               bigint generated always as identity primary key,
    question         text not null,
    lang             text,
    answer           text,
    chunk_ids        bigint[],
    chunk_method     text,
    embedding_model  text,
    latency_ms       integer,
    input_tokens     integer,
    output_tokens    integer,
    cost_usd         numeric(10, 6),
    created_at       timestamptz not null default now()
);

-- Thumbs up/down from users
create table if not exists feedback (
    id          bigint generated always as identity primary key,
    query_id    bigint not null references query_logs(id) on delete cascade,
    helpful     boolean not null,
    comment     text,
    created_at  timestamptz not null default now()
);

-- Top-k search inside one eval run
create or replace function match_chunks(
    query_embedding vector(1024),
    p_chunk_method text,
    p_embedding_model text,
    match_count int default 5
)
returns table (id bigint, document_id bigint, article text, content text, similarity float)
language sql stable
as $$
    select c.id, c.document_id, c.article, c.content,
           1 - (c.embedding <=> query_embedding) as similarity
    from chunks c
    where c.chunk_method = p_chunk_method
      and c.embedding_model = p_embedding_model
    order by c.embedding <=> query_embedding
    limit match_count;
$$;

-- The API connects as the postgres role via DATABASE_URL, which bypasses RLS.
-- Turning RLS on with no policies keeps these tables closed to the public anon key.
alter table documents  enable row level security;
alter table chunks     enable row level security;
alter table query_logs enable row level security;
alter table feedback   enable row level security;
