# Korean Labor RAG

**Live demo:** https://shubham000000.github.io/korean-labor-rag/ · API docs: https://korean-labor-rag-six.vercel.app/docs

Ask about Korean employment law in Korean or English (annual leave, severance pay, dismissal,
working hours, wages) and get a short answer that cites the exact law articles. It answers only
from the law text, and says so when the law does not cover the question.

## Results

Measured on 40 questions (20 Korean, 20 English; 2 are deliberately not covered by these laws):

| Metric | Result |
|---|---|
| Correct answers (graded by an LLM against reference answers) | 87% (Korean 95%, English 79%) |
| Answers citing an expected article | 92% |
| Right article in the top 5 search results | 95% |
| Out-of-scope questions refused | 2 of 2 |
| Median time to write an answer | 5.3 s |

The failures are listed too: [answers](eval/results/answers_gemini.md),
[search with Gemini embeddings](eval/results/retrieval_gemini-embed.md),
[search with bge-m3](eval/results/retrieval_bge-m3.md).
The answer model also did the grading, so read the 87% as an estimate.

## How it works

```
chat page (GitHub Pages)
   -> API (FastAPI on Vercel, Seoul)
        1. embed the question           Gemini embeddings
        2. find the 5 closest chunks    index file shipped with the app (381 chunks)
        3. write a cited answer         Gemini
        4. log the question, optional   Supabase Postgres
```

- **Search does not need a database.** The first version searched in Supabase (pgvector), and the
  demo broke when that database became unavailable. With 381 chunks, comparing against every
  vector in memory is instant and gives the same ranking. pgvector is still supported:
  set `SEARCH_BACKEND=supabase`.
- **Logging is optional.** If Supabase is missing or down, answers still work; only the question
  log and the 👍/👎 buttons are switched off.
- `/health` returns 503 when search cannot start, so an uptime monitor can notice.

## Tools

| Area | Choice |
|---|---|
| API | Python 3.11, FastAPI |
| Embeddings | Gemini (live site); `BAAI/bge-m3` compared in the eval |
| Search | cosine similarity over an index file, or Supabase pgvector; BM25 with `kiwipiepy` for Korean keyword and hybrid search |
| Reranker (eval only) | `BAAI/bge-reranker-v2-m3` |
| Answers | Gemini free tier; Claude is supported in the eval script |
| Hosting | GitHub Pages (page), Vercel (API) |
| CI | GitHub Actions: ruff, pytest, Docker build |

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

## Evaluation

- `eval/questions.jsonl`: each question has the expected answer and its source articles.
- `scripts/eval_retrieval.py` compares 2 chunking methods × 2 embedding models × search modes
  (needs Supabase, where all the runs are stored).
- `scripts/eval_answers.py` answers all 40 questions with the live setup and grades them.

After changing the laws or the chunking, delete the matching file in `data/cache/` and run
`python scripts/build_index.py`. A test fails if the shipped index no longer matches the law text.

## Database setup (optional)

Only needed for question logs, feedback and the retrieval eval.

1. Create a project at supabase.com in the **Seoul (ap-northeast-2)** region.
2. In **SQL Editor**, run the files in `supabase/migrations/` in order.
3. Copy the **Session pooler** connection string into `.env` as `DATABASE_URL` (and into the
   Vercel environment variables for the live site). Never commit `.env`.

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env         # add GEMINI_API_KEY; DATABASE_URL is optional
uvicorn labor_rag.api:app --reload
pytest
```

## CI/CD

- `ci.yml`: on every push to `main` and every pull request, runs ruff, the tests and a Docker build.
- `pages.yml`: publishes the chat page to GitHub Pages.
- Vercel hosts the API.
- `cd.yml`: a template for AWS (ECR + ECS), **not in use**. It is skipped unless `AWS_ROLE_ARN` is
  set, and it still needs a step that points the ECS service at the new image.
