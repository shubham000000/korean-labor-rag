from fastapi import FastAPI

app = FastAPI(title="Korean Labor RAG")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
