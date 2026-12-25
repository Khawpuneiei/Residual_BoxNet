# S3–S6 selection history

This historical snapshot covers the BoxNet diagnosis, human audit, planted-label simulation and training data selection. The [final report](results.md) includes all model comparisons through S13.

## BoxNet diagnosis (S3)

Qwen3-1.7B at level 1 generated 3,200 traces across 400 pool puzzles, with 8 samples per puzzle.

| Measure | Result |
|---|---:|
| Correct traces | 1,831 / 3,200 (57.22%) |
| Traces reaching the token limit | 37.72% |
| Mean tokens per trace | 3,394 |

The problem groups were solved 127, nearly 250, sometimes 19 and never 4. The run was flagged as low-data because the sometimes group had fewer than 30 puzzles.

## Human audit (S4)

The reviewer agreed with the automatic labels on 40 of 40 flagged traces and 10 of 10 random traces. Both groups passed their respective thresholds of 34 and 9. The sample deliberately oversampled flagged traces, so the agreement figures describe the audited cases.

## Planted-label simulation (S5)

The base model generated 2,400 traces from 300 GSM8K training examples. Trace accuracy was 84.17% (2,020 / 2,400).

The simulation planted wrong labels in 10% of the examples over 1,000 placements. Each rule selected up to 60 examples per placement. Trace selection did not pad its selection with ineligible examples.

| Selection rule | Mean selected | Mean planted share | 95% placement interval |
|---|---:|---:|---:|
| Random | 60.00 | 9.92% | 3.33–16.67% |
| Wrong current answer | 60.00 | 44.25% | 39.96–48.33% |
| High loss | 60.00 | 16.85% | 10.00–25.00% |
| Trace | 43.31 | 0.24% | 0.00–2.33% |

The H1 criterion is met in this simulation because the trace interval's upper bound is below the high-loss interval's lower bound. The intervals reflect changes in where errors were planted within the same fixed examples and traces. They exclude uncertainty from sampling new problems. This result does not establish performance on naturally occurring label errors.

## Initial training data selection (S6)

| Training set | Puzzles | Distinct traces | Rows including repeats | Estimated target tokens |
|---|---:|---:|---:|---:|
| A | 77 | 91 | 91 | 252,633 |
| B | 19 | 55 | 82 | 250,735 |
| Random | 139 | 161 | 161 | 500,611 |

S6 requires at least 60 distinct traces per training set. With 19 eligible puzzles and a cap of three traces per puzzle, B could contain at most 57. Two puzzles supplied only two correct answers each, giving 55 in total. Repetition filled the token budget while leaving the distinct count at 55.

### Approved change before training

After the initial S6 failure and before validation or test evaluation, the project owner approved raising the per-puzzle cap for B from three to four. The selector takes the shortest correct traces from the same 19 puzzles. This yielded **71 distinct traces**, 80 rows including repeats and 250,405 estimated target tokens against a budget of 250,000. A and Random matched their original files byte for byte. All three sets passed the 60-trace minimum. This amendment applies to B only. The sequential B2 adapter retains its cap of three.
