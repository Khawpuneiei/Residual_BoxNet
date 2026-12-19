# Partial experiment results

This snapshot covers completed stages S3 and S5. The human audit in S4 is pending, and S6–S13 have not run. The final report and H2–H4 results are not yet available.

## BoxNet diagnosis (S3)

Qwen3-1.7B at level 1 generated 3,200 traces across 400 pool puzzles, with 8 samples per puzzle.

| Measure | Result |
|---|---:|
| Correct traces | 1,831 / 3,200 (57.22%) |
| Traces reaching the token limit | 37.72% |
| Mean tokens per trace | 3,394 |

The problem groups were solved 127, nearly 250, sometimes 19 and never 4. The run was flagged as low-data because the sometimes group had fewer than 30 puzzles. These labels remain provisional until the S4 audit passes.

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
