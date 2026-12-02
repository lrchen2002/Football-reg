# Evaluation summary

| Set | Questions | Passed | Accuracy |
|---|---|---|---|
| player_goals | 15 | 15 | 100% |
| top_scorer | 15 | 15 | 100% |
| match_result | 15 | 15 | 100% |
| refusal | 8 | 8 | 100% |
| hard_cases | 14 | 14 | 100% |
| **all** | 67 | 67 | 100% |

| Latency | Median | 95th percentile |
|---|---|---|
| Total answer time (s) | 2.0 | 3.9 |
| Time to first token (s) | 0.2 | 1.4 |

| Route | Questions |
|---|---|
| hybrid | 3 |
| retrieval | 20 |
| sql | 44 |

| Automatic checks (answered questions) | Count |
|---|---|
| Answers with numbers not found in sources | 0 |
| Answers with names not found in sources | 1 |
| Answers where citations/lists were repaired | 14 |
| Fallback answers built from database facts | 6 |