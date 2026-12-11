-- A fixed-size chunk can span several articles; citations need all of them.
alter table chunks add column if not exists article_ids text[] not null default '{}';

drop function if exists match_chunks(vector, text, text, int);
create function match_chunks(
    query_embedding vector(1024),
    p_chunk_method text,
    p_embedding_model text,
    match_count int default 5
)
returns table (id bigint, article_ids text[], content text, similarity float)
language sql stable
as $$
    select c.id, c.article_ids, c.content,
           1 - (c.embedding <=> query_embedding) as similarity
    from chunks c
    where c.chunk_method = p_chunk_method
      and c.embedding_model = p_embedding_model
    order by c.embedding <=> query_embedding
    limit match_count;
$$;
