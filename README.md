# Which BoxNet failures can a model learn from?

**Adapter A raised BoxNet accuracy from 49.83% to 77.83% while using 49.4% fewer tokens per correct answer.** We trained this LoRA adapter on puzzles where Qwen3-1.7B often found the right answer and then lost it. Each training example ended with the first valid plan.

All 14 stages passed. [Full report](reports/results.md) · [Aggregate results (JSON)](reports/results.json) · [Selection history](reports/partial-results.md)

## Held-out results

Each row covers four attempts on each of 150 unseen level-1 puzzles. We divide all tokens generated across the 600 attempts, including failures, by the number of correct answers.

![BoxNet accuracy and token cost for nine runs. Adapter A scored 77.83% at 3,625 tokens per correct answer. Base scored 49.83% at 7,166.](reports/figures/accuracy-and-cost.svg)

<details>
<summary>Exact scores, correct answers and GSM8K retention</summary>

Changes are in percentage points (pp) relative to the first Base run. The retention check used 100 GSM8K test questions with two draws per question.

| Model | BoxNet correct | Accuracy | Change vs Base (pp) | Tokens per correct | GSM8K |
|---|---:|---:|---:|---:|---:|
| Base | 299/600 | 49.83% | — | 7,166 | 84.5% |
| Base, second seed | 311/600 | 51.83% | +2.00 | 6,856 | 82.5% |
| **A** | **467/600** | **77.83%** | **+28.00** | **3,625** | 85.5% |
| B | 274/600 | 45.67% | −4.17 | 7,957 | 82.0% |
| Random | 297/600 | 49.50% | −0.33 | 7,189 | 83.0% |
| Soup | 455/600 | 75.83% | +26.00 | 3,657 | 83.0% |
| Router | 429/600 | 71.50% | +21.67 | 4,260 | 84.0% |
| Distill | 464/600 | 77.33% | +27.50 | 3,783 | 85.5% |
| Sequential | 458/600 | 76.33% | +26.50 | 3,941 | 84.0% |

</details>

### Where did A improve?

BoxNet is a box-moving puzzle. A simulator checks the plans the model writes as it reasons. Base wrote a valid plan but ended with a wrong or missing answer **214 times**. A did so **30 times**. Most of the reduction came from fewer truncated answers. Failures with no detectable correct plan rose from 87 to 103.

![Base and A lost 184 and 16 correct plans to truncation, overwrote 30 and 14, and failed to produce a detectable correct plan on 87 and 103 draws.](reports/figures/failure-modes.svg)

### Which models solved more puzzles consistently?

A puzzle counts as solved when at least three of four attempts succeed. Distill crossed that threshold on 66 puzzles Base missed and fell below it on 6 that Base solved, a net gain of **60 puzzles**. A gained 60 and lost 2 for a net gain of **58**. This threshold explains why the puzzle ranking differs from accuracy across individual attempts.

![Puzzles crossing the three-of-four success threshold relative to Base. Distill gained 60 net, A gained 58, Sequential gained 55 and Soup gained 52.](reports/figures/puzzle-changes.svg)

### Which accuracy differences are clear?

Each dot shows the first model's accuracy minus the second's in percentage points (pp). The lines span 95% paired bootstrap intervals from 10,000 resamples of whole puzzles. A line crossing zero leaves the direction of the difference uncertain.

![Paired BoxNet accuracy differences. A gained 28.00 points over Base and Soup gained 26.33 over Random. The intervals comparing Soup, Distill and Sequential with A all span zero.](reports/figures/accuracy-differences.svg)

- **H2** passed. A gained 28.00 pp over Base and used 0.506 times as many tokens per correct answer (95% interval 0.454–0.558).
- **H3** passed. Soup beat Random by 26.33 pp. The comparison with A alone showed no clear benefit from adding B.
- **H4** was exploratory. Router trailed Soup by 4.33 pp, with an interval spanning zero. The data also leave the ranking of A, Distill and Sequential uncertain.

## Can reasoning traces help avoid incorrect labels?

In each of 1,000 simulations, we replaced 30 labels in a fixed set of 300 GSM8K training examples. Rules near the **upper left** pick few planted errors and recover many hard, correctly labeled examples. Whiskers show the middle 95% of results as the error locations change.

![GSM8K selection results. Trace selection averaged 0.24% planted errors and 75.06% recall of hard, clean examples. High-loss selection averaged 16.85% errors and 8.63% recall.](reports/figures/label-selection.svg)

Trace selection picked 43.31 examples on average, compared with 60 for high loss. Its mean planted-error share was **0.24%** versus **16.85%** for high loss. Their placement intervals did not overlap, meeting H1. These intervals describe simulated error placements on this sample. [See the selection rules and limitations](reports/results.md#3-planted-errors-on-gsm8k).

The [chart generator](tools/readme_charts.py) uses only the Python standard library. Run `python tools/readme_charts.py` from the repository root to rebuild all five figures from [the published aggregates](reports/results.json).

## Questions

| | Question | Stages |
|---|---|---|
| RQ1 | Do reasoning traces pick fewer wrong training answers than high loss does? | S5 |
| RQ2 | Can training on "found it, then lost it" problems save tokens without losing accuracy? | S6 to S9 |
| RQ3 | Does combining two targeted adapters beat training on random correct traces? | S6 to S9 |
| RQ4 | Which way of combining adapters keeps both skills best? | S9 to S12 |

## Hypotheses and criteria, written before any run

| | Hypothesis | Criterion |
|---|---|---|
| H1 | Trace-based selection picks fewer wrong answers than high loss | The 95% upper bound on the fraction of incorrect answers selected by the trace method is below the 95% lower bound for high-loss answers |
| H2 | Adapter A uses fewer tokens per correct answer than the base model | The 95% upper bound on the ratio of tokens per correct answer for A versus base is below 1, with an accuracy drop no greater than 5 percentage points |
| H3 | The soup of A and B is more accurate than Random | The 95% lower bound on the accuracy difference between Soup and Random is above 0 |
| H4 | A router may keep both skills better than a soup | Exploratory comparison of Router and Soup using accuracy and the number of lost problems |

## How problems are grouped

Residual Growth groups puzzles by how a reasoning model fails, then uses the groups to select training data for LoRA adapters. The initial diagnosis uses eight samples per puzzle and applies the rules in table order.

| Group | Rule | Use |
|---|---|---|
| solved | Final answer is correct at least 7 times | Measure retention on problems the model already solves |
| nearly | A correct plan is followed by a wrong answer, or by no answer, at least twice | Train A to stop and answer after a correct plan |
| sometimes | At least one final answer is correct | Train B on correct, concise answers |
| unclear | A correct plan is lost once, with no correct final answer | Exclude |
| never | No answer is correct | Exclude from training |

Only 19 puzzles qualified for B, even after expanding the pool to 400 puzzles. The [approved change](reports/partial-results.md#approved-change-before-training) from three to four traces per puzzle raised B's distinct training targets from 55 to 71. B alone showed no clear accuracy benefit over Base.

## Models

The experiment used one base model, a second sampling seed for the baseline, and seven trained or combined variants.

| Model | Training data | Role |
|---|---|---|
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | None | Base model, in thinking mode |
| A | nearly | Stop in time |
| B | sometimes | Learn the skill |
| Random | Random correct traces, with the token budget of A and B combined | Control |
| Soup | A and B | Weighted sum of both adapters (PEFT `cat`) |
| Router | A and B | Picks base, A or B for each problem |
| Distill | Answers from A and B as teachers | One student adapter |
| Sequential | New errors, measured after A is merged into the base model | Second growth round |

The completed run used two 12 GB RTX 3060s. The [two-GPU launcher](RUNBOOK.md#two-gpu-execution) ran independent jobs concurrently in S7, S8, S9 and S11. Steps that depend on earlier outputs ran in sequence.

## Data

- **BoxNet** puzzles are generated at six difficulty levels. Calibration selects a level. The splits contain 200 puzzles for diagnosis (200 more if needed), 50 for validation and 150 for testing. The splits are disjoint.
- **[GSM8K](https://huggingface.co/datasets/openai/gsm8k)** supplies 300 training problems for the planted-label test and 100 test problems for retention.
- **Human review** covers 40 flagged traces and 10 random traces before adapter training.

## Experiments

| Stage | Method | Output |
|---|---|---|
| S0 to S1 | Check the machine, run the tests, try a few puzzles | Pass or fail |
| S2 | Calibrate difficulty | Puzzle level |
| S3 | Sample each puzzle 8 times and group the failures | Group counts, time estimate |
| S4 | Human review of 50 traces | Agreement with the automatic labels |
| S5 | Plant wrong answers in GSM8K and compare random, currently wrong, high-loss and trace-based selection | Share of wrong answers picked |
| S6 to S8 | Build the data, train A, B and Random, choose the soup weight on validation | Adapters |
| S9 | Open the test split for the first time | Accuracy, newly solved and newly broken problems, tokens per correct answer, GSM8K retention |
| S10 | Train the router and compare it with a best-in-hindsight oracle | Router accuracy |
| S11 | Distill A and B into one adapter | Same measures as S9 |
| S12 | Merge A, diagnose again, train a second round | Same measures as S9 |
| S13 | Write the report | `runs/REPORT.md`, `runs/results.json` |

Each stage ends with a fixed pass, fail or stop rule. See the [runner guide](RUNBOOK.md).

## Limits

- This case study covers one small model, one training seed and one puzzle family.
- The groups are a guess about what is learnable. Problems in *never* are left out, not shown to be unlearnable.
- The checker only sees plans that the model writes out in full.
- H1 simulates repeated positions of incorrect answers within the same problem set, so its interval does not include uncertainty from resampling problems. H2 and H3 use paired bootstrap at the problem level.
- A result with no observed difference does not establish that the methods are equivalent.

## Run the tests on CPU

Run these Windows commands from the repository root with Python 3.12 or 3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rg.run status
```

The main test suite runs offline after dependencies are installed. It simulates S0 to S13 in a temporary directory, and another test stops a rollout and resumes it. The tiny-model test is skipped unless Torch, Transformers, PEFT and Accelerate are installed.

## Run on a GPU

Use Linux or WSL2, Python 3.12 x86-64, and an NVIDIA GPU with bfloat16 support. Keep at least 40 GB of disk space free **after** installing packages.

```bash
git clone https://github.com/Khawpuneiei/Residual_BoxNet.git
cd Residual_BoxNet
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.lock
python -m pip check
export HF_HOME="$PWD/.cache/huggingface"
python -m rg.run next
python -m rg.run S0
python -m rg.run S1
python -m rg.run next
```

Run one command at a time. CPU tests do not verify the full GPU stack, so S0 and S1 must pass on the target machine first. The final command then prints `python -m rg.run S2`. If an error occurs, stop and read the [runner guide](RUNBOOK.md) before continuing. Models and GSM8K are downloaded when a stage needs them.

For two GPUs, the launcher checks both devices and follows the same stage gates.

```bash
python tools/dual_gpu.py check --devices 0,1
python tools/dual_gpu.py run --devices 0,1
```

`requirements.lock` was resolved for Linux x86-64 with uv. The generation command is at the top of the file. `data/`, `runs/`, caches and model weights are excluded from Git.

## Code map

| Area | Files |
|---|---|
| Commands, state transitions and decisions | [run](rg/run.py), [stages](rg/stages.py), [workflow](rg/workflow.py), [gates](rg/gates.py), [schedule](rg/schedule.py) |
| Problem generation and trace checks | [data](rg/data.py), [boxnet](rg/boxnet.py), [gsm8k](rg/gsm8k.py), [label](rg/label.py), [relabel](rg/relabel.py), [audit](rg/audit.py) |
| Training data and models | [sftdata](rg/sftdata.py), [training](rg/training.py), [backend](rg/backend.py), [scripts](scripts), [router](rg/router.py) |
| Evaluation | [losses](rg/losses.py), [planted](rg/planted.py), [stats](rg/stats.py), [metrics](rg/metrics.py), [probe](rg/probe.py), [report](rg/report.py) |

## References

### Sources for the BoxNet rules

- Chen et al. [CodeSteer: Symbolic-Augmented Language Models via Code/Text Guidance](https://arxiv.org/abs/2502.04350) (SymBench)
- Chen et al. [R1-Code-Interpreter: LLMs Reason with Code via Supervised and Multi-stage Reinforcement Learning](https://arxiv.org/abs/2505.21668)

### Related work

- Anantha et al. [BoostLoRA: Growing Effective Rank by Boosting Adapters](https://arxiv.org/abs/2604.27308), for training on remaining errors
- Wang et al. [ROM: Real-time Overthinking Mitigation via Streaming Detection and Intervention](https://arxiv.org/abs/2603.22016), for learning when to stop
- Zhao et al. [Let LRMs Break Free from Overthinking via Self-Braking Tuning](https://arxiv.org/abs/2505.14604), for learning when to stop
- Mindermann et al. [Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt](https://arxiv.org/abs/2206.07137) (RHO-LOSS), for example selection
