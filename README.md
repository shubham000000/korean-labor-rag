# Korean Labor RAG

**Live demo:** https://korean-labor-rag-six.vercel.app · API docs: https://korean-labor-rag-six.vercel.app/docs

A Korean–English question-answering assistant over public Korean employment rules
(근로기준법, 고용노동부 FAQs on 연차 and 퇴직금), with citations, a measured evaluation, and a
production deployment on AWS.

## Tools and technologies

| Area | Choice | Why |
|---|---|---|
| Language | Python 3.11 | |
| API | FastAPI + Uvicorn | async, typed, auto docs |
| Database + vector store | Supabase (managed Postgres + pgvector), Seoul region | one database for vectors, logs and feedback; free tier, no local DB to run |
| Embeddings (compare 2) | `BAAI/bge-m3` (open, multilingual) vs. an API embedding (OpenAI `text-embedding-3-large` or Cohere multilingual) | the core of the eval |
| Korean text | article-aware chunking (조 / ①② paragraphs) vs. fixed-size; `kiwipiepy` later for keyword search | chunking is one axis of the eval |
| Reranker (optional) | `BAAI/bge-reranker-v2-m3` | better top-k |
| LLM | Claude or GPT via API | answer generation with citations |
| Orchestration | plain Python first; LlamaIndex or LangChain only if it saves real code | keeps the pipeline readable |
| Evaluation | own script + `ragas` | retrieval hit rate, answer correctness, citation accuracy |
| Experiment tracking | MLflow or a results CSV in the repo | compare runs |
| Observability | structured JSON logs, Langfuse (optional) | latency and cost per question |
| Feedback + dashboard | thumbs up/down table in Postgres, Streamlit dashboard | |
| Packaging | Docker, docker-compose locally | |
| Cloud | AWS: ECR, ECS Fargate, Secrets Manager, CloudWatch (database on Supabase) | Seoul region `ap-northeast-2` |
| CI/CD | GitHub Actions | lint, test, build, deploy via OIDC |

## Data

`data/laws/` holds the current text of four laws, taken from the
[legalize-kr](https://github.com/legalize-kr/legalize-kr) mirror of law.go.kr
(Korean statutes are not protected by copyright, 저작권법 제7조):

| File | Law | Articles |
|---|---|---|
| `lsa.md` | 근로기준법 | 128 |
| `lsa_decree.md` | 근로기준법 시행령 | 74 |
| `rbp.md` | 근로자퇴직급여 보장법 | 68 |
| `rbp_decree.md` | 근로자퇴직급여 보장법 시행령 | 79 |

`python scripts/fetch_laws.py` downloads them again. If the law changes, re-check the eval answers.
`src/labor_rag/corpus.py` parses them into articles and strips amendment notes, deleted
paragraphs and the addenda (부칙).

## Chunking methods compared

| Method | How | Chunks |
|---|---|---|
| `fixed` | each law cut every 500 characters (50 overlap), ignoring article boundaries | 280 |
| `article` | one chunk per article, split at ①② paragraphs when long, each chunk starts with its law and article | 381 |

## Evaluation plan

- `eval/questions.jsonl`: 40 questions, 20 Korean and 20 English, each with the expected answer and
  the source articles. Two (`ko-20`, `en-20`) are deliberately not covered by these laws:
  the right answer is to say so, not to guess.
- Grid: 2 chunking methods × 2 embedding models = 4 runs.
- Report per run: retrieval hit@5 (was a source article retrieved?), answer correctness,
  citation correctness, refusal on the out-of-scope questions, latency p50/p95, cost per question.
- Publish the failures, not just the averages.

## Database setup (Supabase)

1. Create a project at supabase.com and pick the **Seoul (ap-northeast-2)** region.
2. In **SQL Editor**, run `supabase/migrations/0001_init.sql`. It enables pgvector and creates
   `documents`, `chunks`, `query_logs`, `feedback` and the `match_chunks` search function.
3. **Project Settings > Database > Connection string**: copy the **Session pooler** URL into
   `.env` as `DATABASE_URL`. The direct connection is IPv6-only, which many networks lack.
4. Never commit `.env` (it is in `.gitignore`). For deployment, put `DATABASE_URL` in
   AWS Secrets Manager, not in GitHub.

The dashboard can read `query_logs` and `feedback` straight from Supabase.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env         # paste your Supabase connection string
uvicorn labor_rag.api:app --reload
pytest
```

## CI/CD

- `ci.yml`: on every push and pull request, runs ruff, the tests, and a Docker build.
- `cd.yml`: on push to `main`, builds the image, pushes it to ECR and redeploys the ECS service.
  It is skipped until you set these repository **variables**: `AWS_ROLE_ARN`, `ECR_REPOSITORY`,
  `ECS_CLUSTER`, `ECS_SERVICE`. It authenticates with GitHub OIDC, so no AWS keys are stored in GitHub.
