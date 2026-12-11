# Retrieval eval: bge-m3

38 answerable questions (the 2 out-of-scope ones are scored later, at the answer step).
A hit means a chunk citing one of the question's source articles is in the top 5.
`all sources` = every source article of the question appears in the top 5.
Query embedding on this machine: 220 ms/question.

| chunking | lang | n | hit@1 | hit@5 | MRR | all sources@5 | search ms (p50) |
|---|---|---|---|---|---|---|---|
| fixed | ko | 19 | 63% | 89% | 0.73 | 84% | 179 |
| fixed | en | 19 | 58% | 89% | 0.69 | 89% | 58 |
| fixed | all | 38 | 61% | 89% | 0.71 | 87% | 93 |
| article | ko | 19 | 63% | 84% | 0.73 | 79% | 44 |
| article | en | 19 | 74% | 89% | 0.80 | 89% | 41 |
| article | all | 38 | 68% | 87% | 0.76 | 84% | 41 |

## Misses (no source article in top 5)

| chunking | id | question | expected | top-3 retrieved |
|---|---|---|---|---|
| fixed | ko-04 | 퇴직금은 어떤 근로자가 받을 수 있나요? | 근로자퇴직급여 보장법 제4조 | 근로자퇴직급여 보장법 시행령 제8조, 근로자퇴직급여 보장법 시행령 제9조, 근로자퇴직급여 보장법 시행령 제9조의2, 근로자퇴직급여 보장법 제10조 |
| fixed | ko-17 | 퇴사하면 남은 월급과 수당은 언제까지 받아야 하나요? | 근로기준법 제36조 | 근로자퇴직급여 보장법 시행령 제38조, 근로자퇴직급여 보장법 시행령 제39조, 근로자퇴직급여 보장법 시행령 제3조, 근로자퇴직급여 보장법 시행령 제3조의2 |
| fixed | en-11 | Does my employer have to give me a pay slip? | 근로기준법 제48조 | 근로기준법 시행령 제22조, 근로기준법 시행령 제23조, 근로기준법 시행령 제23조의2, 근로기준법 시행령 제26조 |
| fixed | en-12 | How long do I have to claim unpaid wages? | 근로기준법 제49조 | 근로기준법 시행령 제23조의5, 근로기준법 시행령 제23조의6, 근로기준법 시행령 제23조의7, 근로기준법 제31조 |
| article | ko-04 | 퇴직금은 어떤 근로자가 받을 수 있나요? | 근로자퇴직급여 보장법 제4조 | 근로자퇴직급여 보장법 시행령 제17조, 근로자퇴직급여 보장법 제23조의12, 근로자퇴직급여 보장법 제9조 |
| article | ko-05 | 퇴직금은 얼마나 받나요? | 근로자퇴직급여 보장법 제8조 | 근로자퇴직급여 보장법 시행령 제18조, 근로자퇴직급여 보장법 제17조, 근로자퇴직급여 보장법 제9조 |
| article | ko-08 | 퇴직금을 청구할 수 있는 기간이 정해져 있나요? | 근로자퇴직급여 보장법 제10조 | 근로자퇴직급여 보장법 제17조, 근로자퇴직급여 보장법 제8조, 근로자퇴직급여 보장법 제9조 |
| article | en-12 | How long do I have to claim unpaid wages? | 근로기준법 제49조 | 근로기준법 제31조, 근로기준법 제60조, 근로기준법 제61조 |
| article | en-18 | How is the average wage calculated? | 근로기준법 제2조 | 근로기준법 시행령 제2조, 근로기준법 시행령 제5조, 근로기준법 시행령 제6조 |
