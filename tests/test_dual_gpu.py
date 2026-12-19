import json
import threading
from types import SimpleNamespace

import pytest

from tools import dual_gpu as dual


def test_parallel_uses_distinct_slots_and_preserves_order():
    barrier = threading.Barrier(2, timeout=5)

    def job():
        slot = dual.SLOT.get()
        barrier.wait()
        return slot

    assert dual.parallel([job, job]) == [0, 1]
    assert dual.SLOT.get() == 0


def test_parallel_does_not_start_more_work_after_failure():
    barrier = threading.Barrier(2, timeout=5)
    started = []

    def fail():
        barrier.wait()
        raise RuntimeError("failed")

    def other():
        barrier.wait()
        threading.Event().wait(0.1)

    with pytest.raises(RuntimeError, match="failed"):
        dual.parallel([fail, other, lambda: started.append(True)])
    assert not started


def test_rollout_routes_gpu_and_isolates_heartbeat(tmp_path, monkeypatch):
    monkeypatch.setattr(dual, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(dual, "ROOT", tmp_path)
    monkeypatch.setattr(dual, "DEVICE_IDS", ("GPU-a", "GPU-b"))
    monkeypatch.setattr(dual, "DEVICE_INDICES", (0, 1))
    (tmp_path / "runs").mkdir()
    output = tmp_path / "runs" / "result.jsonl"
    calls = []

    def fake_run(cmd, *, cwd, env, check):
        calls.append((cmd, cwd, env, check))
        (cwd / "runs" / "heartbeat.json").write_text(json.dumps({
            "file": str(output), "tok_s": 123,
        }), encoding="utf-8")

    monkeypatch.setattr(dual.subprocess, "run", fake_run)
    token = dual.SLOT.set(1)
    try:
        speed = dual.routed_rollout("boxnet", tmp_path / "problems.jsonl", output,
                                    "remote/model", None, 4, 1, 4096,
                                    {"gpu_mem": 0.88, "max_num_seqs": 24})
    finally:
        dual.SLOT.reset(token)
    cmd, cwd, env, check = calls[0]
    assert speed == 123 and check
    assert env["CUDA_VISIBLE_DEVICES"] == "1"
    assert env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert cwd == tmp_path / "runs" / "dual_gpu" / "gpu1"
    assert cmd[cmd.index("--out") + 1] == str(output)
    assert not (tmp_path / "runs" / "heartbeat.json").exists()


def test_rejects_insufficient_vram():
    with pytest.raises(RuntimeError, match="free VRAM"):
        dual.check_devices([{"name": "busy", "total": 12000, "free": 1000}], 0.88)


def test_run_isolates_stages_in_subprocesses(monkeypatch):
    monkeypatch.chdir(dual.ROOT)
    commands = iter(("python -m rg.run S10", "python -m rg.run S11", "FINISHED"))
    monkeypatch.setattr(dual.run, "status", lambda: {})
    monkeypatch.setattr(dual.run, "next_command", lambda _: next(commands))
    calls = []

    def fake_run(cmd, *, cwd):
        calls.append((cmd, cwd))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(dual.subprocess, "run", fake_run)
    assert dual.main(["run", "--devices", "1,0", "--gpu-mem", "0.8"]) == 0
    assert [cmd[2] for cmd, _ in calls] == ["S10", "S11"]
    assert all(cwd == dual.ROOT and cmd[3:] == ["--devices", "1,0", "--gpu-mem", "0.8"]
               for cmd, cwd in calls)
