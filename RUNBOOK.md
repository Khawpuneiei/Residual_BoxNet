# Runner and Handoff Guide

## Getting started

Read the [README](README.md) to set up Linux or WSL2. Activate the virtual environment from the repository root every time. Check free disk space with `df -h .` and the GPU with `nvidia-smi` before starting.

```bash
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
python -m rg.run next
python -m rg.run status
```

Run one stage at a time. When no stage is active, use the command printed by `next`. If the machine stops while a stage is marked running, inspect the existing process and heartbeat before restarting. Example for logging S3:

```bash
mkdir -p runs
nohup python -m rg.run S3 >> runs/S3.log 2>&1 &
echo $!
tail -n 30 runs/S3.log
```

Check the status, GPU, and log every 20 minutes. Track only PIDs for jobs you started. A heartbeat describes the latest rollout file; check its filename and timestamp before using it. Training and loss calculations do not write rollout heartbeats. Report the stage, completed traces, speed, remaining time, gate, issues, and next action.

| Output from `next` | Action |
|---|---|
| Python command | Check that no duplicate job is active, then run the command |
| WAIT FOR HUMAN | Send the owner the review file locations and wait for all labels before running `next` again |
| ESCALATE | Stop and report the stage, command, last 30 log lines, applicable rule, attempted fix, and relevant files. After addressing the cause, run that stage again directly |
| FINISHED | Read `runs/REPORT.md` alongside `runs/results.json` |

Do not fill in human review results on someone else's behalf. Do not upload traces, data, or weights. Do not use test results to make decisions, and do not change prompts, thresholds, or hypotheses during the experiment. Report only results recorded in files from the run.

## Two-GPU execution

On Linux or WSL2, the optional launcher schedules independent work on two NVIDIA GPUs. Run it from the repository root with the experiment environment active.

```bash
python tools/dual_gpu.py check --devices 0,1
python tools/dual_gpu.py run --devices 0,1
```

`check` verifies GPU identity, BF16 support and free VRAM. `run` follows the existing stage gates and stops when human review or escalation is required. Each stage runs in a fresh process to release CUDA memory before the next stage. Complete the S4 audit first and place the reviewed CSV at `runs/S4/audit.csv` with its original identifiers and columns intact. Do not run a second experiment process alongside the launcher.

S7 trains independent adapters concurrently. S8 evaluates the individual adapters concurrently before the original soup selection and retry logic. S9 evaluates independent arms concurrently, and S11 generates the two teacher sets concurrently. Other steps remain sequential where they depend on earlier results. Each GPU gets its own vLLM process and VRAM budget. `--gpu-mem` and `--max-num-seqs` apply per worker.

Monitor rollout progress in `runs/dual_gpu/gpu0/runs/heartbeat.json` and `runs/dual_gpu/gpu1/runs/heartbeat.json`. The slot numbers follow the order in `--devices`. The launcher records its hash and GPU UUIDs in `runs/dual_gpu/launcher.json` on the first GPU stage from S7 onward. Keep the same launcher and GPU order when resuming. Two workers also need additional host RAM. If WSL runs out of RAM, preserve the checkpoints and use the original single-GPU stage runner until sufficient RAM is available.

For a single stage, replace `run` with the stage name, such as `S7`. The existing stage lock and prerequisite checks still apply.

## Stages

| Stage | Work and conditions |
|---|---|
| S0 | Check Linux/CUDA versions and 40 GB free space, run pytest, and create smoke, calibration, and GSM8K training splits |
| S1 | G1 checks completion and presence of a final plan across 5 problems × 2 samples |
| S2 | G2 selects a level from 6 levels × 20 problems × 4 samples, records it in `runs/config.json`, and creates pool and validation splits |
| S3 | Freeze config and code; diagnose a 200 × 8 pool with G3, extend by another 200 problems if needed, and record the time estimate in `runs/S3/schedule.json` |
| S4 | Create the audit sheet and wait for G4 |
| S5 | While S4 is waiting, run 300 × 8 GSM8K planted examples, calculate loss for correct and incorrect answers, and simulate H1 |
| S6 | After S4 and S5 pass, build A, B, and R with at least 60 distinct targets per set. The [approved B limit](reports/partial-results.md#approved-change-before-training) is four traces per puzzle before budget repeats. A, R and B2 retain a limit of three |
| S7 | Train A and B at rank 16 and R at rank 32; check G5 after each run |
| S8 | Check G6 on validation for base, A, B, R, and an equally weighted soup. Choose a weight within 2 percentage points of the best accuracy that uses the fewest tokens per correct answer |
| S9 | Open the test split and GSM8K retention set for the first time. Evaluate base, base2 with another seed, A, B, R, and soup. Resample the first 30 test puzzles with an 8,192-token limit for base |
| S10 | Train a router on pool prompts and group labels. Score its choices by reusing S9 answers and compare with an oracle that chooses the best arm in hindsight |
| S11 | Have A answer nearly problems and B answer sometimes problems, then train D at rank 32. Check G5 and G6 before testing |
| S12 | Combine A with base and evaluate on a new pool. Train B2 at rank 16 on a new sometimes round that was not never in the first round, merge the model, and check validation before testing |
| S13 | Write the seven-part report from files in `runs` and deliver it for review |

Datasets are created once in order of use. If the pool must be extended, create the extra split before test and remove previously used problems. Do not create test or retention files before S9. Keep `config.yaml` as the original; read the selected level and model from `runs/config.json`.

## Human review

Open `runs/S4/audit.md` to review each problem, the system label, the correct-plan position, and the end of the response. Compare each row with `runs/S4/audit.csv`. Fill `human_agrees` with `y` or `n`, and optionally add an explanation in `note`. Preserve the row order and columns, and save as UTF-8. To inspect a full trace, look up its id and sample in `runs/S3/base_pool.traces.jsonl` or `base_extra.traces.jsonl`.

After all 50 rows are complete, run `python -m rg.run S4` again. The gate requires agreement on at least 34 of 40 suspicious items and 9 of 10 random items. If it fails, inspect disagreements in `runs/S4/summary.json` and escalate for parser review.

## Automated responses

| Rule | Action |
|---|---|
| A1 | After a failed smoke, try a 6144-token limit once, then try level 1. Stop if it still fails |
| A2, A4, A7, A8, A11 | Stop and escalate with evidence |
| A3 | Switch to Qwen3-0.6B and repeat smoke and calibration once |
| A5 | Extend the pool by generating traces only for new problems |
| A6 | Inspect 100 unsuccessful traces at 25%, 50%, 75%, and 100% of reasoning. If stopping early, report how many were checked; if 15 are reached, report possible hidden overthinking |
| A9 | If NaN occurs, retry training once with learning rate 5e-5 |
| A10 | Rerun a missing round with the same seed. Training saves only model weights, so restart the missing round without restoring the optimizer |
| A12 | Retry once per adapter with half the budget. If a soup has an issue, recheck its components and reevaluate the relevant soup |
| A13 | Record any accuracy drop and continue without tuning |

When estimated runtime exceeds 30 hours, the system reduces work in this order: S12, S11, A/B retention, then planted set size to 150. Always retain base2, Random, and human review. Check per-stage decisions in `runs/S*/events.json` and overly long rows in `runs/adapters/*/input.json`.

## Handling problems

| Symptom | Response |
|---|---|
| Existing rollout heartbeat is over 15 minutes old and GPU is at 0% | Check logs and PID, stop only the job you started, then rerun the stage |
| Out of memory while loading vLLM | Try `--gpu-mem 0.80` |
| Out of memory while generating traces | Reduce to `--max-num-seqs 16`, then 12 |
| vLLM reports frequent preemption | Restart with `--max-num-seqs 16` |
| Out of memory during training | Try `--max-len 4096` and report how many rows were truncated |
| GPU utilization below 70% without memory warnings | In the next run, try 32 and 48 concurrent sequences and keep the faster setting |
| Throughput below 150 token/s | Check for other GPU jobs with `nvidia-smi`; if none, escalate |
| More than 60% of responses hit the token limit or repeat for a long time | Record the observation and keep the sampling settings |
| Free disk space below 10 GB | Stop and escalate; preserve all traces |
| GPU stays above 85°C for 10 minutes | Pause for 10 minutes before continuing |

Only adjust the three options listed in the table. Stop and escalate if no row matches the issue, or if the same issue persists after the prescribed fix. Do not edit STATUS by hand. When a rollout is interrupted, completed id/sample pairs are skipped and incomplete lines are regenerated. Regrouping requests can change the seeds of remaining samples compared with an uninterrupted run.
