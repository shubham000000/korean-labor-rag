"""Connection to Supabase Postgres (pgvector). The app talks plain SQL, so any Postgres works."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = ""


@lru_cache
def settings() -> Settings:
    return Settings()


def connect():
    import psycopg
    from pgvector.psycopg import register_vector

    url = settings().database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set; copy .env.example to .env")
    # prepare_threshold=None: required for Supabase's transaction pooler (port 6543)
    conn = psycopg.connect(url, prepare_threshold=None)
    register_vector(conn)
    return conn
