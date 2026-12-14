"""Run a single stage or inspect the next legal transition."""
import argparse
import csv
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import backend
from .io import RUNS, read, write

STAGES = tuple(f"S{i}" for i in range(14))
STATUS = RUNS / "STATUS.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def status():
    if STATUS.exists():
        return read(STATUS)
    return {s: dict(state="todo", gate=None, action=None, started=None, finished=None) for s in STAGES}


@contextmanager
def stage_lock():
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "stage.lock").open("a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("a stage is already active") from exc
        yield


def ready_for_review():
    sheet = RUNS / "S4" / "audit.csv"
    if not sheet.is_file():
        return False
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    return len(records) == 50 and all((r.get("human_agrees") or "").strip() for r in records)


def next_command(state):
    for s in STAGES:
        row = state[s]
        if row["state"] == "done":
            continue
        if row["state"] == "failed":
            return "ESCALATE: " + " ".join(str(row["action"]).splitlines())
        if row["state"] == "waiting_human" and not ready_for_review():
            if s == "S4" and state["S5"]["state"] != "done":
                continue
            return "WAIT FOR HUMAN"
        return f"python -m rg.run {s}"
    return "FINISHED"


def show(state):
    print(f"{'Stage':6} {'State':14} {'Gate':8} {'Started':25} {'Finished':25} Action")
    for s, r in state.items():
        print(f"{s:6} {r['state']:14} {r['gate'] or '-':8} {r['started'] or '-':25} "
              f"{r['finished'] or '-':25} {r['action'] or '-'}")
    hb = RUNS / "heartbeat.json"
    try:
        print("Heartbeat", json.dumps(read(hb)) if hb.exists() else "none")
    except json.JSONDecodeError:
        print("Heartbeat updating")
    print("Free VRAM (MiB)", backend.gpu_free() or "unavailable")


def freeze():
    paths = [Path("config.yaml"), RUNS / "config.json", *Path("rg").glob("*.py"),
             *Path("scripts").glob("*.py")]
    hashes = {str(p): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in sorted(paths)}
    path = RUNS / "S3" / "frozen.json"
    if not path.exists():
        write(path, hashes, exclusive=True)
    elif read(path) != hashes:
        raise ValueError("experiment inputs or code changed since S3")


def run_stage(stage, overrides=None):
    from .stages import Experiment
    from .workflow import GateFailure

    with stage_lock():
        state = status()
        for earlier in STAGES[:STAGES.index(stage)]:
            if stage == "S5" and earlier == "S4" and state[earlier]["state"] == "waiting_human":
                continue
            if state[earlier]["state"] != "done":
                raise RuntimeError(f"{stage} requires {earlier} to be done")
        row = state[stage]
        if row["state"] == "done":
            print(stage, row["gate"], row["action"])
            return True
        cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
        if STAGES.index(stage) >= 3:
            freeze()
            cfg = read(RUNS / "config.json")
        options = {"gpu_mem": cfg["gpu_mem"], "max_num_seqs": cfg["max_num_seqs"], "max_len": 5120}
        options.update(overrides or {})
        row.update(state="running", started=now(), finished=None, gate=None, action=None)
        write(STATUS, state)
        experiment = None
        try:
            experiment = Experiment(stage, cfg, options)
            gate, action = getattr(experiment, stage)()
            result = {"PASS": "done", "WARN": "done", "WAIT": "waiting_human"}.get(gate, "failed")
        except GateFailure as exc:
            gate, action, result = "FAIL", str(exc), "failed"
        except BaseException as exc:
            row.update(state="failed", gate="ERROR", action=f"{stage} {type(exc).__name__} {exc}",
                       finished=now())
            write(STATUS, state)
            if experiment is not None:
                experiment.log("execution", ("ERROR", row["action"]))
            raise
        row.update(state=result, gate=gate, action=action, finished=now())
        write(STATUS, state)
        print(stage, gate, action, flush=True)
        return result != "failed"


def main(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("command", choices=(*STAGES, "next", "status"))
    p.add_argument("--gpu-mem", type=float)
    p.add_argument("--max-num-seqs", type=int)
    p.add_argument("--max-len", type=int)
    args = vars(p.parse_args(argv))
    cmd = args.pop("command")
    changes = {k: v for k, v in args.items() if v is not None}
    if any(n <= 0 for n in changes.values()) or not 0 < changes.get("gpu_mem", 1) <= 1:
        p.error("positive values required and gpu-mem must not exceed 1")
    if cmd in ("next", "status") and changes:
        p.error("overrides require a stage")
    if cmd == "next":
        print(next_command(status()))
    elif cmd == "status":
        show(status())
    else:
        try:
            return 0 if run_stage(cmd, changes) else 1
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"ESCALATE: {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
