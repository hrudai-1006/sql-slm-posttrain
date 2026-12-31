# SQL SLM Post-Training — Per-Case Evaluation Report

All metrics below are generated reproducibly with zero external API keys against real read-only SQLite databases.

## Suite: `spider_test` (n=100)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **61.00** | [52.0, 70.0] | 100.00 | 100.00 | 100.00 | 97.00 | 4361 | 21849 |
| `sft` | **50.00** | [41.0, 60.0] | 100.00 | 100.00 | 100.00 | 61.00 | 4458 | 18672 |
| `sft_grpo` | **52.00** | [42.0, 62.0] | 100.00 | 100.00 | 100.00 | 66.00 | 4679 | 18745 |
| `grpo_direct` | **60.00** | [51.0, 69.0] | 100.00 | 100.00 | 100.00 | 96.00 | 4837 | 11543 |

### Execution Accuracy by Difficulty

| Variant | easy EX (%) | hard EX (%) | medium EX (%) |
| --- | ---: | ---: | ---: |
| `base` | 89.7 (n=29) | 28.6 (n=28) | 62.8 (n=43) |
| `sft` | 96.5 (n=29) | 14.3 (n=28) | 41.9 (n=43) |
| `sft_grpo` | 96.5 (n=29) | 14.3 (n=28) | 46.5 (n=43) |
| `grpo_direct` | 89.7 (n=29) | 28.6 (n=28) | 60.5 (n=43) |

### Failure Category Counts (Last Variant)

| Failure Category | Count |
| --- | ---: |
| JOIN / multi-table logic error | 12 |
| Missed JOIN | 8 |
| Hallucinated column or table | 8 |
| GROUP BY / HAVING / aggregation error | 5 |
| ORDER BY / LIMIT / column mismatch | 2 |
| Subquery / set-op logic error | 2 |
| WHERE filter / literal mismatch | 2 |
| Syntax or ambiguity error | 1 |

### Spot-Check Wins: `base` fails → `grpo_direct` succeeds (2 cases)

- **`dog_kennels` (medium)** — How much does the most recent treatment cost?
  - `base`: `SELECT MAX(cost_of_treatment) FROM Treatments;`
  - `grpo_direct`: `SELECT cost_of_treatment
FROM Treatments
ORDER BY date_of_treatment DESC
LIMIT 1;`
  - Gold: `SELECT cost_of_treatment FROM Treatments ORDER BY date_of_treatment DESC LIMIT 1`
- **`pets_1` (hard)** — What are the ids of the students who do not own cats as pets?
  - `base`: `SELECT Student.StuID FROM Student LEFT JOIN Has_Pet ON Student.StuID = Has_Pet.StuID WHERE PetType != 'cat'`
  - `grpo_direct`: `SELECT Student.StuID
FROM Student
WHERE StuID NOT IN (SELECT StuID FROM Has_Pet WHERE PetID = (SELECT PetID FROM Pets WHERE PetType = 'cat'))`
  - Gold: `SELECT stuid FROM student EXCEPT SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pettype = 'cat'`

Full per-case CSV: [`results_spider_test.csv`](results_spider_test.csv)

## Suite: `synthetic_ood` (n=50)

| Variant | EX (%) | 95% CI | Format (%) | Syntax (%) | Read-Only (%) | Schema (%) | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | **92.00** | [84.0, 98.0] | 100.00 | 100.00 | 100.00 | 98.00 | 3256 | 4525 |
| `sft` | **86.00** | [76.0, 94.0] | 100.00 | 100.00 | 100.00 | 90.00 | 2453 | 3410 |
| `sft_grpo` | **84.00** | [72.0, 94.0] | 100.00 | 100.00 | 100.00 | 90.00 | 2565 | 3448 |
| `grpo_direct` | **92.00** | [84.0, 98.0] | 100.00 | 100.00 | 100.00 | 98.00 | 3459 | 4912 |

### Execution Accuracy by Difficulty

| Variant | easy EX (%) | hard EX (%) |
| --- | ---: | ---: |
| `base` | 100.0 (n=29) | 81.0 (n=21) |
| `sft` | 100.0 (n=29) | 66.7 (n=21) |
| `sft_grpo` | 100.0 (n=29) | 61.9 (n=21) |
| `grpo_direct` | 100.0 (n=29) | 81.0 (n=21) |

### Failure Category Counts (Last Variant)

| Failure Category | Count |
| --- | ---: |
| ORDER BY / LIMIT / column mismatch | 1 |
| Hallucinated column or table | 1 |
| Subquery / set-op logic error | 1 |
| GROUP BY / HAVING / aggregation error | 1 |

### Spot-Check Wins: `base` fails → `grpo_direct` succeeds (0 cases)


Full per-case CSV: [`results_synthetic_ood.csv`](results_synthetic_ood.csv)
