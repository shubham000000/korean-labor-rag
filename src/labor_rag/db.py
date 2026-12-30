"""Connection to Supabase Postgres (pgvector). The app talks plain SQL, so any Postgres works."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = ""


@lru_cache
def settings() -> Settings:
    return Settings()


def connect(timeout_s: int = 10):
    import psycopg
    from pgvector.psycopg import register_vector

    url = settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env")
    # prepare_threshold=None: required for Supabase's transaction pooler (port 6543).
    # Keepalives + timeouts: some networks (e.g. IPv6 with NAT64) silently drop idle
    # connections; without these a query on a dead connection waits forever instead of
    # failing fast so the caller can reconnect.
    conn = psycopg.connect(
        url,
        prepare_threshold=None,
        connect_timeout=timeout_s,
        keepalives=1,
        keepalives_idle=15,
        keepalives_interval=5,
        keepalives_count=3,
    )
    conn.execute("set statement_timeout = '20s'")
    conn.commit()
    register_vector(conn)
    return conn
