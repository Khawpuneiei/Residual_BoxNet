# Residual Growth · BoxNet

**Results pending.** No real experiment results are available yet. Examples used in tests are synthetic and only verify the code.

This project tests whether grouping problems by how a model fails can improve training data selection and LoRA composition. We use the BoxNet simulator to inspect plans in generated text, and GSM8K to measure the effect of training on incorrect answers and the retention of math ability.

| Group | Rule over 8 samples per problem, in priority order | Use |
|---|---|---|
| solved | Final answer is correct at least 7 times | Measure retention on problems the model already solves |
| nearly | A correct plan is followed by a wrong answer at least twice | Train A to stop and answer after a correct plan |
| sometimes | At least one final answer is correct | Train B on correct, concise answers |
| unclear | A correct plan is followed by a wrong answer once, with no correct answer | Exclude |
| never | No answer is correct | Exclude from training |

Random samples correct answers with a total token budget equal to A and B combined. The composition methods are a weighted PEFT `cat` soup, a router that selects one model per problem, distillation from teachers A and B, and a sequential residual that measures new errors after combining A.

## Run tests on CPU

Use Python 3.12 or 3.13 from the repository root. On Windows, run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m rg.run status
```

The main test suite runs offline after dependencies are installed. It simulates S0–S13 in a temporary directory using `boxnet.solve` and deliberately corrupted plans. Another test stops a rollout process and resumes it with a vLLM simulator. The tiny-model test runs when Torch, Transformers, PEFT, and Accelerate are installed; it creates a randomly initialized Qwen3 model locally.

## Run on a GPU

Use Linux or WSL2, Python 3.12 x86-64, and an NVIDIA GPU with bfloat16 support. The target is an RTX 3060 with 12 GB of VRAM. Run one job at a time, check the GPU with `nvidia-smi`, and keep at least 40 GB of free disk space on the working drive **after** installing packages. Keep the run directory and cache on a drive with enough space.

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

Run one command at a time. After S0 and S1 pass on the target machine, the final command prints `python -m rg.run S2`. If an error occurs, stop and read the [runner handoff guide](RUNBOOK.md) before continuing. GSM8K and Hugging Face models are downloaded when a stage needs them.

`requirements.lock` was resolved for Linux x86-64 with uv; the generation command is at the top of the file. CPU tests do not verify the full GPU stack. Run S0 and S1 on the target machine.

## Evaluation criteria

| Hypothesis | Preregistered criterion |
|---|---|
| H1 | The 95% upper bound on the fraction of incorrect answers selected by the trace method is below the 95% lower bound for high-loss answers |
| H2 | The 95% upper bound on the ratio of tokens per correct answer for A versus base is below 1, with an accuracy drop no greater than 5 percentage points |
| H3 | The 95% lower bound on the accuracy difference between Soup and Random is above 0 |
| H4 | Exploratory comparison of Router and Soup using accuracy and the number of lost problems |

H1 simulates repeated positions of incorrect answers within the same problem set, so its interval does not include uncertainty from resampling problems. H2–H3 use paired bootstrap at the problem level. A result with no observed difference does not establish that the methods are equivalent.

## Code map

| Area | Files |
|---|---|
| Commands, state transitions, and decisions | [run](rg/run.py), [stages](rg/stages.py), [workflow](rg/workflow.py), [gates](rg/gates.py), [schedule](rg/schedule.py) |
| Problem generation and trace checks | [data](rg/data.py), [boxnet](rg/boxnet.py), [gsm8k](rg/gsm8k.py), [label](rg/label.py), [relabel](rg/relabel.py), [audit](rg/audit.py) |
| Training data and models | [sftdata](rg/sftdata.py), [training](rg/training.py), [backend](rg/backend.py), [scripts](scripts), [router](rg/router.py) |
| Evaluation | [losses](rg/losses.py), [planted](rg/planted.py), [stats](rg/stats.py), [metrics](rg/metrics.py), [probe](rg/probe.py), [report](rg/report.py) |

`data/`, `runs/`, caches, and model weights are excluded from Git. After S13, the main results are in `runs/REPORT.md` and `runs/results.json`.

## References

The BoxNet rules are based on [SymBench / CodeSteer](https://arxiv.org/abs/2502.04350) and [R1-Code-Interpreter](https://arxiv.org/abs/2505.21668). This repository implements problem generation and checking. The math dataset is [OpenAI GSM8K](https://huggingface.co/datasets/openai/gsm8k), and the base model is [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B).

Related work includes [BoostLoRA](https://arxiv.org/abs/2604.27308) for training on remaining errors; [ROM](https://arxiv.org/abs/2603.22016) and [Self-Braking Tuning](https://arxiv.org/abs/2505.14604) for learning when to stop; and [RHO-LOSS](https://arxiv.org/abs/2206.07137) for example selection.

