# Retrieval eval: gemini-embed

38 answerable questions (19 Korean, 19 English). The 2 out-of-scope questions are scored at the answer step.

- **hit@1 / hit@5**: a chunk citing a source article is ranked 1st / in the top 5.
- **MRR**: 1 ÷ rank of the first correct chunk, averaged (1.0 = always first).
- **all sources@5**: every source article of the question is in the top 5.
- `fixed` chunks span 2.35 articles on average, so they get more chances to count as a hit, but give less precise citations.
- keyword = Kiwi nouns + 2-character pieces, BM25. hybrid = reciprocal rank fusion of vector top-20 and keyword top-20. rerank = bge-reranker-v2-m3 over the hybrid top-10.

| chunking | mode | hit@1 | hit@5 | MRR | all sources@5 | hit@1 ko / en | hit@5 ko / en |
|---|---|---|---|---|---|---|---|
| fixed | vector | 66% | 84% | 0.75 | 76% | 74% / 58% | 89% / 79% |
| fixed | keyword | 32% | 42% | 0.35 | 42% | 63% / 0% | 84% / 0% |
| fixed | hybrid | 66% | 84% | 0.74 | 79% | 74% / 58% | 89% / 79% |
| article | vector | 87% | 95% | 0.90 | 95% | 84% / 89% | 95% / 95% |
| article | keyword | 26% | 34% | 0.29 | 34% | 53% / 0% | 68% / 0% |
| article | hybrid | 79% | 95% | 0.85 | 95% | 68% / 89% | 95% / 95% |

Median time per question on this machine (excluding query embedding): vector 48 ms · keyword 2 ms · hybrid 52 ms.

## Misses (no source article in top 5)

| chunking | mode | misses | question ids |
|---|---|---|---|
| fixed | vector | 6 | ko-04, ko-05, en-05, en-07, en-12, en-19 |
| fixed | keyword | 22 | ko-04, ko-17, ko-19, en-01, en-02, en-03, en-04, en-05, en-06, en-07, en-08, en-09, en-10, en-11, en-12, en-13, en-14, en-15, en-16, en-17, en-18, en-19 |
| fixed | hybrid | 6 | ko-04, ko-17, en-05, en-07, en-12, en-19 |
| article | vector | 2 | ko-04, en-18 |
| article | keyword | 25 | ko-01, ko-03, ko-04, ko-09, ko-17, ko-19, en-01, en-02, en-03, en-04, en-05, en-06, en-07, en-08, en-09, en-10, en-11, en-12, en-13, en-14, en-15, en-16, en-17, en-18, en-19 |
| article | hybrid | 2 | ko-04, en-18 |

### Misses of the best setup: article + vector

| id | question | expected | top-3 retrieved |
|---|---|---|---|
| ko-04 | 퇴직금은 어떤 근로자가 받을 수 있나요? | 근로자퇴직급여 보장법 제4조 | 근로자퇴직급여 보장법 제8조, 근로기준법 제86조, 근로자퇴직급여 보장법 제9조 |
| en-18 | How is the average wage calculated? | 근로기준법 제2조 | 근로기준법 시행령 제23조의6, 근로기준법 시행령 제6조, 근로기준법 시행령 제3조 |
