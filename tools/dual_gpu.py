"""Run independent experiment work on two GPUs without editing frozen code."""

import argparse
import csv
import hashlib
import io
import os
import subprocess
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rg import backend, data, run, stages
from rg.io import DATA, RUNS, read, rows, write, write_rows
from rg.workflow import GateFailure

SLOT = ContextVar("dual_gpu_slot", default=0)
DEVICE_IDS = ()
DEVICE_INDICES = ()


def inventory(indices):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free",
         "--format=csv,noheader,nounits"], text=True, capture_output=True, check=True,
    )
    devices = {}
    for index, uuid, name, total, free in csv.reader(io.StringIO(result.stdout)):
        devices[int(index)] = dict(uuid=uuid.strip(), name=name.strip(),
                                   total=int(total), free=int(free))
    if len(indices) != 2 or len(set(indices)) != 2 or any(i not in devices for i in indices):
        raise ValueError("select two distinct visible NVIDIA GPU indices")
    return [devices[i] for i in indices]


def child_env(slot=None):
    slot = SLOT.get() if slot is None else slot
    env = os.environ.copy()
    # vLLM's device mapping expects integer indices in this version.
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(DEVICE_INDICES[slot])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    return env

def check_devices(devices, gpu_mem):
    for d in devices:
        if d["free"] < gpu_mem * d["total"] + 256:
            raise RuntimeError(f'Not enough free VRAM on {d["name"]} ({d["free"]} MiB free)')
    test = (
        "import sys,torch; assert torch.cuda.is_available(); "
        "assert torch.cuda.is_bf16_supported(); "
        "assert str(torch.cuda.get_device_properties(0).uuid).lower() == "
        "sys.argv[1].removeprefix('GPU-').lower(); "
        "x=torch.ones((256,256),device='cuda',dtype=torch.bfloat16); "
        "assert (x@x).sum().item()>0; torch.cuda.synchronize()"
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(subprocess.run, [sys.executable, "-c", test, DEVICE_IDS[i]],
                                   env=child_env(i), check=True) for i in range(2)]
        for future in futures:
            future.result()


def parallel(jobs):
    """Run at most one job per GPU and stop scheduling after an exception."""
    jobs = list(jobs)
    results = [None] * len(jobs)
    failed = threading.Event()

    def invoke(slot, fn):
        token = SLOT.set(slot)
        try:
            return fn()
        except BaseException:
            failed.set()
            raise
        finally:
            SLOT.reset(token)

    with ThreadPoolExecutor(max_workers=2) as executor:
        pending, next_job = {}, 0
        for slot in range(min(2, len(jobs))):
            pending[executor.submit(invoke, slot, jobs[next_job])] = (slot, next_job)
            next_job += 1
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            available = []
            for future in done:
                slot, index = pending.pop(future)
                results[index] = future.result()
                available.append(slot)
            for slot in available:
                if not failed.is_set() and next_job < len(jobs):
                    pending[executor.submit(invoke, slot, jobs[next_job])] = (slot, next_job)
                    next_job += 1
    return results


def routed_script(name, *args):
    if backend.shutil.disk_usage(RUNS).free < 10e9:
        raise RuntimeError("under 10 GB free, preserve all traces")
    cmd = [sys.executable, "-m", f"scripts.{name}", *map(str, args)]
    print(f"GPU {SLOT.get()}: " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=child_env(), check=True)


def local_model(model):
    p = Path(model)
    return str(p.resolve()) if p.exists() else str(model)


def routed_rollout(task, path, output, model, adapter, k, seed, limit, options):
    if output.exists():
        with output.open("rb+") as f:
            for line in iter(f.readline, b""):
                if not line.endswith(b"\n"):
                    f.truncate(f.tell() - len(line))
                    break
    if backend.shutil.disk_usage(RUNS).free < 10e9:
        raise RuntimeError("under 10 GB free, preserve all traces")
    slot_dir = (RUNS / "dual_gpu" / f"gpu{SLOT.get()}").resolve()
    (slot_dir / "runs").mkdir(parents=True, exist_ok=True)
    args = ["--task", task, "--problems", str(path.resolve()), "--out", str(output.resolve()),
            "--model", local_model(model), "--k", str(k), "--seed", str(seed),
            "--max-tokens", str(limit), "--gpu-mem", str(options["gpu_mem"]),
            "--max-num-seqs", str(options["max_num_seqs"])]
    if adapter:
        args += ["--adapter", str(Path(adapter).resolve())]
    cmd = [sys.executable, "-m", "scripts.rollout", *args]
    print(f"GPU {SLOT.get()}: " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=slot_dir, env=child_env(), check=True)
    heartbeat = slot_dir / "runs" / "heartbeat.json"
    if heartbeat.exists():
        h = read(heartbeat)
        if Path(h["file"]) == output.resolve():
            return h["tok_s"]
    return None


class DualExperiment(stages.Experiment):
    def __init__(self, *args, **kwargs):
        self._log_lock = threading.Lock()
        self._source_lock = threading.Lock()
        super().__init__(*args, **kwargs)

    def log(self, name, decision):
        with self._log_lock:
            return super().log(name, decision)

    def roll(self, arm, split, problems, k, **kwargs):
        with self._source_lock:
            source = self.dir / f"{split}.problems.jsonl"
            if not source.exists():
                write_rows(source, problems, exclusive=True)
        return super().roll(arm, split, problems, k, **kwargs)

    def S7(self):
        names = ("A", "B", "R")
        paths = parallel(lambda name=name: str(self.train(name)) for name in names)
        write(self.dir / "adapters.json", dict(zip(names, paths)))
        return "PASS", "G5 passed for A, B and Random"

    def S8(self):
        ps = rows(DATA / "box_val.jsonl")
        reference = self.roll("base", "val", ps, self.cfg["k"]["val"])[3]
        paths = read(RUNS / "S7" / "adapters.json")
        parallel(lambda name=name: self.val(name, ps, reference, adapter=paths[name])
                 for name in ("A", "B", "R"))
        # The original stage handles retries, soup selection and all gates.
        return super().S8()

    def S9(self):
        cfg = self.cfg
        data.box_split("test", cfg["level"], cfg["splits"]["test"])
        data.gsm_split("retention", cfg["gsm8k"]["retention"])
        paths = read(RUNS / "S8" / "choice.json")["adapters"]
        parallel(lambda arm=arm: self.test(arm, adapter=paths.get(arm))
                 for arm in ("base", "base2", "A", "B", "R", "soup"))
        # The original stage reuses the completed evaluations and runs the long probe.
        return super().S9()

    def S11(self):
        if "S11" in self.cuts:
            return super().S11()
        ps, _, _, groups = stages.pool()
        paths = read(RUNS / "S8" / "choice.json")["adapters"]
        def teacher(arm, group):
            subset = [p for p in ps if groups[p["id"]] == group]
            return self.roll(arm, f"teacher_{arm}", subset, self.cfg["k"]["teacher"],
                             adapter=paths[arm])
        parallel((lambda: teacher("A", "nearly"), lambda: teacher("B", "sometimes")))
        return super().S11()


def record_manifest():
    manifest = RUNS / "dual_gpu" / "launcher.json"
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    spec = {"launcher_sha256": hashlib.sha256(source).hexdigest(),
            "gpu_uuids": list(DEVICE_IDS)}
    if manifest.exists():
        if read(manifest) != spec:
            raise RuntimeError("dual GPU launcher or GPU mapping changed since the first run")
    else:
        write(manifest, spec, exclusive=True)


def main(argv=None):
    global DEVICE_IDS, DEVICE_INDICES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", *run.STAGES))
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--gpu-mem", type=float)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--max-len", type=int)
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != ROOT:
        parser.error("run from the repository root")
    overrides = {k: v for k, v in vars(args).items()
                 if k in ("gpu_mem", "max_num_seqs", "max_len") and v is not None}
    if any(v <= 0 for v in overrides.values()) or overrides.get("gpu_mem", 1) > 1:
        parser.error("invalid GPU options")
    if args.command == "run":
        while True:
            nxt = run.next_command(run.status())
            if not nxt.startswith("python -m rg.run "):
                print(nxt)
                return 0 if nxt == "FINISHED" else 2
            stage = nxt.split()[-1]
            cmd = [sys.executable, str(Path(__file__).resolve()), stage,
                   "--devices", args.devices]
            for name, value in overrides.items():
                cmd += ["--" + name.replace("_", "-"), str(value)]
            # Each stage exits before the next starts, releasing CUDA allocator caches.
            result = subprocess.run(cmd, cwd=ROOT)
            if result.returncode:
                return result.returncode
    indices = tuple(int(i) for i in args.devices.split(","))
    devices = inventory(indices)
    DEVICE_IDS = tuple(d["uuid"] for d in devices)
    DEVICE_INDICES = indices
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(indices[0])
    print("GPU slots:", [(d["name"], d["free"]) for d in devices], flush=True)
    if args.command == "check":
        check_devices(devices, overrides.get("gpu_mem", 0.88))
        print("Both GPUs passed the BF16 CUDA check", flush=True)
        return 0
    backend.script, backend.rollout = routed_script, routed_rollout
    stages.Experiment = DualExperiment
    stage = args.command
    state = run.status()
    if state[stage]["state"] == "done":
        print(stage, state[stage]["gate"], state[stage]["action"])
        return 0
    for earlier in run.STAGES[:run.STAGES.index(stage)]:
        if stage == "S5" and earlier == "S4" and state[earlier]["state"] == "waiting_human":
            continue
        if state[earlier]["state"] != "done":
            raise RuntimeError(f"{stage} requires {earlier} to be done")
    if stage in ("S7", "S8", "S9", "S10", "S11", "S12"):
        fresh = inventory(indices)
        if tuple(d["uuid"] for d in fresh) != DEVICE_IDS:
            raise RuntimeError("GPU mapping changed")
        check_devices(fresh, overrides.get("gpu_mem", read(RUNS / "config.json")["gpu_mem"]))
        record_manifest()
    return 0 if run.run_stage(stage, overrides) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError, GateFailure) as exc:
        print(f"ESCALATE: {exc}", file=sys.stderr)
        sys.exit(1)
