# Answer eval: gemini-3.1-flash-lite, article chunks + vector retrieval (gemini-embed)

38 in-scope and 2 out-of-scope questions; top 5 chunks per question.

| metric | all | ko | en |
|---|---|---|---|
| answer correct (grader) | 87% | 95% | 79% |
| cites a source article | 92% | 95% | 89% |
| wrongly refused | 3% | 0% | 5% |
| correctly refused out-of-scope | 100% | 100% | 100% |

- Citation precision (share of cited articles that are expected sources): 77%. Low precision is not always wrong: a related article can be a fair extra citation.
- Latency per answer: median 5.3 s, max 12.7 s.
- Cost per answer: 0.00 US cents (answers only; grading 0.00 USD in total).

## Answers that were wrong, refused, or uncited

| id | question | answer (start) | why |
|---|---|---|---|
| ko-04 | 퇴직금은 어떤 근로자가 받을 수 있나요? | 퇴직금은 계속근로기간이 1년 이상인 근로자가 받을 수 있습니다[1]. 계속근로기간 1년에 대하여 30일분 이상의 평균임금을 퇴직금으로 지급받게 됩니다[1]. | The assistant's answer is incomplete because it omits the critical eligibility condition regarding the average weekly working hours (15 hours or more). This condition is explicitly required by law and included in the reference answer. |
| en-03 | Can my employer fire me or treat me unfavorably for taking annual leave? | NOT_COVERED: The provided documents do not state whether an employer can fire or treat a worker unfavorably specifically | refused |
| en-04 | Does the employer have to pay for unused annual leave if it asked me to use it? | If an employer properly follows the legal procedures for promoting the use of annual leave, such as notifying the worker | The assistant's answer mentions 'specified timeframes' but fails to provide the specific legal deadlines (6 months and 2 months) required by the reference answer. |
| en-09 | Are public holidays paid days off for private-sector workers? | Employers must provide paid leave for public holidays defined by presidential decree to their employees [2]. These holid | The assistant incorrectly states that New Year's Day is an exception to the paid public holidays, which contradicts the reference answer and the Labor Standards Act. |
| en-18 | How is the average wage calculated? | The average wage is calculated by taking the total wages paid during the relevant period, excluding temporary wages and  | The assistant's answer fails to mention the fundamental calculation method (total wages divided by the total number of days) and fails to address the essential rule that the average wage cannot be lower than the ordinary wage, which is a critical part of the reference answer. |
