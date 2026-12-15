# Retrieval eval: bge-m3

38 answerable questions (19 Korean, 19 English). The 2 out-of-scope questions are scored at the answer step.

- **hit@1 / hit@5**: a chunk citing a source article is ranked 1st / in the top 5.
- **MRR**: 1 ÷ rank of the first correct chunk, averaged (1.0 = always first).
- **all sources@5**: every source article of the question is in the top 5.
- `fixed` chunks span 2.35 articles on average, so they get more chances to count as a hit, but give less precise citations.
- keyword = Kiwi nouns + 2-character pieces, BM25. hybrid = reciprocal rank fusion of vector top-20 and keyword top-20. rerank = bge-reranker-v2-m3 over the hybrid top-10.

| chunking | mode | hit@1 | hit@5 | MRR | all sources@5 | hit@1 ko / en | hit@5 ko / en |
|---|---|---|---|---|---|---|---|
| fixed | vector | 61% | 89% | 0.71 | 87% | 63% / 58% | 89% / 89% |
| fixed | keyword | 32% | 42% | 0.35 | 42% | 63% / 0% | 84% / 0% |
| fixed | hybrid | 66% | 89% | 0.75 | 87% | 74% / 58% | 89% / 89% |
| fixed | hybrid+rerank | 68% | 82% | 0.72 | 79% | 74% / 63% | 84% / 79% |
| article | vector | 68% | 87% | 0.76 | 84% | 63% / 74% | 84% / 89% |
| article | keyword | 26% | 34% | 0.29 | 34% | 53% / 0% | 68% / 0% |
| article | hybrid | 71% | 89% | 0.78 | 89% | 68% / 74% | 89% / 89% |
| article | hybrid+rerank | 66% | 92% | 0.76 | 92% | 74% / 58% | 95% / 89% |

Median time per question on this machine (excluding query embedding): vector 69 ms · keyword 5 ms · hybrid 93 ms · hybrid+rerank 29012 ms.

## Misses (no source article in top 5)

| chunking | mode | misses | question ids |
|---|---|---|---|
| fixed | vector | 4 | ko-04, ko-17, en-11, en-12 |
| fixed | keyword | 22 | ko-04, ko-17, ko-19, en-01, en-02, en-03, en-04, en-05, en-06, en-07, en-08, en-09, en-10, en-11, en-12, en-13, en-14, en-15, en-16, en-17, en-18, en-19 |
| fixed | hybrid | 4 | ko-04, ko-17, en-11, en-12 |
| fixed | hybrid+rerank | 7 | ko-04, ko-08, ko-17, en-05, en-11, en-12, en-18 |
| article | vector | 5 | ko-04, ko-05, ko-08, en-12, en-18 |
| article | keyword | 25 | ko-01, ko-03, ko-04, ko-09, ko-17, ko-19, en-01, en-02, en-03, en-04, en-05, en-06, en-07, en-08, en-09, en-10, en-11, en-12, en-13, en-14, en-15, en-16, en-17, en-18, en-19 |
| article | hybrid | 4 | ko-04, ko-09, en-12, en-18 |
| article | hybrid+rerank | 3 | ko-04, en-12, en-18 |

### Misses of the best setup: article + hybrid

| id | question | expected | top-3 retrieved |
|---|---|---|---|
| ko-04 | 퇴직금은 어떤 근로자가 받을 수 있나요? | 근로자퇴직급여 보장법 제4조 | 근로자퇴직급여 보장법 제9조, 근로자퇴직급여 보장법 시행령 제17조, 근로자퇴직급여 보장법 시행령 제3조의2 |
| ko-09 | 회사가 해고하려면 언제 미리 알려줘야 하나요? | 근로기준법 제26조 | 근로기준법 제27조, 근로기준법 시행령 제10조, 근로기준법 제24조 |
| en-12 | How long do I have to claim unpaid wages? | 근로기준법 제49조 | 근로기준법 제61조, 근로기준법 제31조, 근로기준법 제60조 |
| en-18 | How is the average wage calculated? | 근로기준법 제2조 | 근로기준법 시행령 제6조, 근로기준법 시행령 제5조, 근로기준법 시행령 제2조 |
