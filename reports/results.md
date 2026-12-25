# Residual growth on BoxNet

All 14 stages passed. The run covered 17,096 generated answers in 40 rollouts, with no planned experiments skipped. [Aggregate results](results.json) · [Selection history](partial-results.md) · [Experiment code](https://github.com/Khawpuneiei/Residual_BoxNet/tree/20020698bc8d07620022059446d9ed6f3ab48ffc)

## 1. What improved?

**Adapter A answered 467 of 600 held-out BoxNet draws correctly, up from 299 for Base.** It also reduced the average cost of a correct answer from 7,166 to 3,625 generated tokens. A trained on puzzles where the model had already written a correct plan but sometimes lost it before answering.

| Question | Result | Interpretation |
|---|---|---|
| H1 · Does trace selection avoid planted errors? | Planted share averaged 0.24% for trace selection and 16.85% for high loss. | Supported in this simulation. The placement intervals do not overlap. |
| H2 · Does A save tokens while preserving accuracy? | A/Base tokens per correct answer = 0.506, 95% interval [0.454, 0.558]. Accuracy rose 28.00 percentage points (pp). | Supported. A used 49.4% fewer tokens per correct answer. |
| H3 · Does Soup outperform Random? | Soup gained 26.33 pp, 95% interval [+21.33, +31.33]. | Supported. The comparison uses the same total target token budget. |
| H4 · Does Router preserve both skills better than Soup? | Router trailed Soup by 4.33 pp, 95% interval [−9.00, +0.17]. | Exploratory. The interval spans zero, and Router lost more correct plans. |

The highest observed accuracy was A's 77.83%. Distill achieved 77.33%, Sequential 76.33% and Soup 75.83%. None of their paired differences from A clearly separated the models on this test set.

## 2. Diagnosis and training data

Qwen3-1.7B completed calibration at all six difficulty levels. Accuracy was 50.00%, 8.75%, 2.50%, 1.25%, 0% and 0% respectively, with 80 draws per level. The calibration rule selected level 1.

On 400 pool puzzles with eight samples each, Base answered 1,831 of 3,200 draws correctly (57.22%). It hit the 4,096-token limit on 37.72% of draws. The pool contained 127 solved, 250 nearly, 19 sometimes, 0 unclear and 4 never puzzles. The human reviewer agreed with 40/40 flagged and 10/10 randomly selected labels. This audit oversampled flagged draws.

| Adapter | Training source | Puzzles | Distinct targets | Rows | Estimated target tokens | Rank | Steps |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Nearly, ending after a correct plan | 77 | 91 | 91 | 252,633 | 16 | 12 |
| B | Sometimes, shortest correct answers first | 19 | 71 | 80 | 250,405 | 16 | 10 |
| Random | Random correct pool answers | 139 | 161 | 161 | 500,611 | 32 | 21 |
| Distill | Correct answers from A and B | 142 | 173 | 173 | 501,395 | 32 | 22 |
| B2 | Sometimes after merging A | 70 | 84 | 84 | 252,031 | 16 | 11 |

Distill used two teachers. A generated 1,000 answers for 250 nearly puzzles and B generated 76 answers for 19 sometimes puzzles. For Sequential, the model with A merged answered 1,305 of 1,600 fresh pool draws correctly. With four draws per puzzle, 213 puzzles were solved, 82 nearly, 101 sometimes and 4 never. The B2 selection excluded puzzles originally classified as never.

### Validation

Each validation score covers 50 separate puzzles with four draws per puzzle. All variants passed the answer-format check. S8 selected weight **1.0 for each adapter** in the sum of the A and B LoRA updates. S9 then opened the test split. S11 and S12 used the same validation checks for their respective models.

| Stage | Model | Correct | Accuracy |
|---|---|---:|---:|
| S8 | Base | 115/200 | 57.50% |
| S8 | A | 168/200 | 84.00% |
| S8 | B | 103/200 | 51.50% |
| S8 | Random | 112/200 | 56.00% |
| S8 | Soup 0.5 | 150/200 | 75.00% |
| S8 | Soup 0.7 | 152/200 | 76.00% |
| S8 | Soup 1.0 | 166/200 | 83.00% |
| S11 | Distill | 154/200 | 77.00% |
| S12 | Sequential | 163/200 | 81.50% |

## 3. Planted errors on GSM8K

Base answered 2,020 of 2,400 draws correctly on 300 GSM8K training problems. Each of 1,000 placements replaced 10% of the reference answers with wrong answers. Each rule selected up to 60 problems. Trace selection left unused slots empty when fewer than 60 qualified.

| Rule | Mean picked | Mean planted share [95% interval] | Mean recall of hard, clean problems |
|---|---:|---:|---:|
| Random | 60.00 | 9.92% [3.33%, 16.67%] | 19.99% |
| Wrong current answer | 60.00 | 44.25% [39.96%, 48.33%] | 58.15% |
| High loss | 60.00 | 16.85% [10.00%, 25.00%] | 8.63% |
| Trace | 43.31 | 0.24% [0.00%, 2.33%] | 75.06% |

A hard problem fell outside the solved group under its clean reference answer. The intervals cover changes in error placement on these fixed examples and traces. They do not measure variation across new datasets or naturally occurring errors.

## 4. Held-out comparisons

The same 150 BoxNet puzzles contributed four draws each. Accuracy is the fraction of correct draws. Each interval below measures the difference from the first Base run in percentage points. The paired bootstrap resampled puzzles 10,000 times with seed 0, keeping all four draws together. Tokens per correct answer equals all generated tokens divided by the number of correct draws. The GSM8K column uses two draws for each of 100 separate test questions.

| Model | BoxNet correct | Accuracy | Change vs Base, pp [95% interval] | Tokens per correct | GSM8K |
|---|---:|---:|---:|---:|---:|
| Base | 299/600 | 49.83% | Reference | 7,166 | 84.5% |
| Base, second seed | 311/600 | 51.83% | +2.00 [−2.67, +6.67] | 6,856 | 82.5% |
| A | 467/600 | 77.83% | +28.00 [+23.00, +33.00] | 3,625 | 85.5% |
| B | 274/600 | 45.67% | −4.17 [−8.83, +0.50] | 7,957 | 82.0% |
| Random | 297/600 | 49.50% | −0.33 [−5.17, +4.50] | 7,189 | 83.0% |
| Soup | 455/600 | 75.83% | +26.00 [+21.17, +31.00] | 3,657 | 83.0% |
| Router | 429/600 | 71.50% | +21.67 [+16.67, +27.00] | 4,260 | 84.0% |
| Distill | 464/600 | 77.33% | +27.50 [+22.33, +32.50] | 3,783 | 85.5% |
| Sequential | 458/600 | 76.33% | +26.50 [+21.33, +31.83] | 3,941 | 84.0% |

### What changed at the puzzle level?

A puzzle counts as solved when at least three of four answers are correct. Newly solved and newly broken count transitions across that threshold relative to Base. A lost draw contains a correct plan in the reasoning followed by a wrong or missing answer. The last column counts distinct puzzles with at least one such draw.

| Model | Newly solved | Newly broken | Lost draws / 600 | Puzzles with a loss / 150 |
|---|---:|---:|---:|---:|
| Base | 0 | 0 | 214 | 116 |
| Base, second seed | 17 | 18 | 216 | 115 |
| A | 60 | 2 | 30 | 27 |
| B | 11 | 13 | 242 | 119 |
| Random | 18 | 19 | 216 | 116 |
| Soup | 57 | 5 | 35 | 30 |
| Router | 45 | 2 | 76 | 53 |
| Distill | 66 | 6 | 39 | 35 |
| Sequential | 63 | 8 | 45 | 35 |

### Routing and combination

Router learned to predict the pool group from the prompt. Its five-fold accuracy was 67.42% on 396 eligible pool prompts, versus 63.13% for always choosing the largest group. On BoxNet it chose A for 101 puzzles, Base for 42 and B for 7. A hindsight oracle chose the best of those three arms after seeing the outcomes and scored 80.33%. Sampling noise inflates this reference. Both methods reused the S9 draws.

Soup beat Random, but the data do not establish that adding B helped A. The exploratory differences from A were −2.00 pp for Soup [−5.83, +1.83], −0.50 pp for Distill [−4.67, +3.67] and −1.50 pp for Sequential [−5.67, +2.67]. These 95% intervals are unadjusted for multiple comparisons.

## 5. Stopping and length sensitivity

Base lost 184 draws to truncation and overwrote a correct plan on 30 more. For A those counts fell to 16 and 14. The strict immediate-stop check found only one stop for Base and five for A. No candidate at those stops was wrong. Six stops are too few to estimate the risk of stopping on an incorrect plan.

On the first 30 test puzzles, Base answered 108 of 120 fresh draws correctly at 8,192 tokens. Among 39 positions that previously had a truncated correct plan, 35 produced a correct answer on resampling. These samples used a longer limit and fresh generation. They cannot show what would have happened if the original answers had simply continued.

## 6. Changes and run checks

- The level-2 smoke test passed on its prescribed 6,144-token retry. The main evaluation kept the 4,096-token limit.
- S3 added 200 pool puzzles after the initial 200. The run still had only 19 sometimes puzzles and carries a low-data warning.
- S5 resumed from a checkpoint. Completed draw identifiers were preserved. The position-based sampler can assign different seeds to the remaining draws after a restart.
- Before adapter training, validation and held-out testing, the owner approved [raising B's selection cap from three to four](partial-results.md#approved-change-before-training). This yielded 71 distinct targets, up from 55, with the 60-target minimum and 250,000-token budget unchanged. A and Random stayed byte-identical. B2 retained a cap of three.
- All five training runs completed their planned steps. No rows exceeded the 5,120-token training limit. Two 12 GB RTX 3060s ran parallel jobs in S7, S8, S9 and S11. Dependent steps ran sequentially.
- The final checks verified disjoint BoxNet splits, complete and unique problem/sample pairs, training sources and matched evaluation draws. Recomputing the planted simulation and paired comparisons reproduced the recorded metrics.

## 7. Limits and data access

This experiment used one model, one training seed, one puzzle family and a small test set. Base's second sampling seed measures some generation variability. The intervals do not capture training-seed variation. The simulator sees only explicit plans. B's limited pool and the small GSM8K retention sample warrant caution. A difference that spans zero does not establish equivalence.

The [JSON file](results.json) preserves the S13 results and adds aggregate validation, training, routing, retention and diagnostic summaries. In the JSON, `R` means Random and `D` means Distill. Rates and accuracy differences use fractions. The H1 arrays contain the mean and the two placement bounds. The other interval arrays hold lower and upper limits. Individual traces, human annotations, data and model weights stay local.
