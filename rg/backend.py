"""The only boundary to model libraries and GPU processes."""
import json
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from . import data
from .io import RUNS, read, write

ROOT = Path(__file__).resolve().parents[1]


def gpu_free():
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                           text=True, capture_output=True, timeout=10, check=True)
        return [int(s) for s in p.stdout.splitlines()]
    except (OSError, ValueError, subprocess.SubprocessError):
        return []


def preflight(cfg):
    packages = ["torch", "vllm", "transformers", "datasets", "accelerate", "peft",
                "scikit-learn", "pytest", "numpy", "PyYAML"]
    versions = {}
    for name in packages:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    free = shutil.disk_usage(RUNS).free / 1e9
    info = {"platform": platform.system(), "python": platform.python_version(), "free_gb": free,
            "versions": versions, "vram_free_mib": gpu_free()}
    write(RUNS / "S0" / "versions.json", info)
    print(json.dumps(info), flush=True)
    errors = []
    if platform.system() != "Linux":
        errors.append("Linux/WSL2 required for vLLM")
    if free < 40:
        errors.append(f"only {free:.1f} GB free, need 40 GB")
    if not info["vram_free_mib"]:
        errors.append("no NVIDIA GPU visible")
    missing = [k for k, v in versions.items() if not v]
    if missing:
        errors.append("missing " + ", ".join(missing))
    if errors:
        raise RuntimeError(" | ".join(errors))
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("PyTorch requires a CUDA device with bfloat16 support")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
    data.prepare(cfg)


@lru_cache(maxsize=3)
def tokenizer(model):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model)


def script(name, *args):
    if shutil.disk_usage(RUNS).free < 10e9:
        raise RuntimeError("under 10 GB free, preserve all traces")
    cmd = [sys.executable, "-m", f"scripts.{name}", *map(str, args)]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def rollout(task, path, output, model, adapter, k, seed, limit, options):
    # Discard only a torn final record, even if the writer died mid UTF-8 character.
    if output.exists():
        with output.open("rb+") as f:
            for line in iter(f.readline, b""):
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
    script("rollout", "--task", task, "--problems", path, "--out", output, "--model", model,
           "--k", k, "--seed", seed, "--max-tokens", limit, "--gpu-mem", options["gpu_mem"],
           "--max-num-seqs", options["max_num_seqs"], *(["--adapter", adapter] if adapter else []))
    heartbeat = RUNS / "heartbeat.json"
    if heartbeat.exists():
        h = read(heartbeat)
        if Path(h["file"]) == output:
            return h["tok_s"]
    return None


def train(model, dataset, out, lr, rank, max_len):
    script("train", "--model", model, "--data", dataset, "--out", out,
           "--lr", lr, "--rank", rank, "--max-len", max_len, "--seed", 0)


def merge(model, adapters, out, weight=None):
    marker = out / "complete.json"
    spec = {"model": str(model), "adapters": list(map(str, adapters)), "weight": weight}
    if marker.exists():
        if read(marker) != spec:
            raise ValueError(f"incompatible merge in {out}")
    else:
        cmd = "bake" if weight is None else "soup"
        extra = [] if weight is None else ["--weights", weight, weight]
        script("merge", cmd, "--base", model, "--adapters", *adapters, "--out", out, *extra)
        write(marker, spec)
    return out if weight is None else out / "soup"
