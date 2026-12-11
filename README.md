# Korean Labor RAG

A Korean–English question-answering assistant over public Korean employment rules
(근로기준법, 고용노동부 FAQs on 연차 and 퇴직금), with citations, a measured evaluation, and a
production deployment on AWS.

## Tools and technologies

| Area | Choice | Why |
|---|---|---|
| Language | Python 3.11 | |
| API | FastAPI + Uvicorn | async, typed, auto docs |
| Vector store | PostgreSQL + pgvector (AWS RDS) | one database for vectors, logs and feedback |
| Embeddings (compare 2) | `BAAI/bge-m3` (open, multilingual) vs. an API embedding (OpenAI `text-embedding-3-large` or Cohere multilingual) | the core of the eval |
| Korean text | `kiwipiepy` (morpheme splitting), sentence splitting | Korean-aware chunking vs. fixed-size |
| Reranker (optional) | `BAAI/bge-reranker-v2-m3` | better top-k |
| LLM | Claude or GPT via API | answer generation with citations |
| Orchestration | plain Python first; LlamaIndex or LangChain only if it saves real code | keeps the pipeline readable |
| Evaluation | own script + `ragas` | retrieval hit rate, answer correctness, citation accuracy |
| Experiment tracking | MLflow or a results CSV in the repo | compare runs |
| Observability | structured JSON logs, Langfuse (optional) | latency and cost per question |
| Feedback + dashboard | thumbs up/down table in Postgres, Streamlit dashboard | |
| Packaging | Docker, docker-compose locally | |
| Cloud | AWS: ECR, ECS Fargate, RDS Postgres, Secrets Manager, CloudWatch | Seoul region `ap-northeast-2` |
| CI/CD | GitHub Actions | lint, test, build, deploy via OIDC |

## Evaluation plan

- 40 questions: 20 Korean, 20 English, each with a known answer and source article.
- Grid: 2 chunking methods × 2 embedding models = 4 runs.
- Report per run: retrieval hit@5, answer correctness, citation correctness, latency p50/p95, cost per question.
- Publish the failures, not just the averages.

Example questions are in `eval/questions.example.jsonl`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
docker compose up db          # pgvector
uvicorn labor_rag.api:app --reload
pytest
```

## CI/CD

- `ci.yml`: on every push and pull request, runs ruff, the tests, and a Docker build.
- `cd.yml`: on push to `main`, builds the image, pushes it to ECR and redeploys the ECS service.
  It is skipped until you set these repository **variables**: `AWS_ROLE_ARN`, `ECR_REPOSITORY`,
  `ECS_CLUSTER`, `ECS_SERVICE`. It authenticates with GitHub OIDC, so no AWS keys are stored in GitHub.
