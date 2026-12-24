"""CPU end-to-end coverage. Only the expensive model and network boundaries are fake."""
import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml

from rg import audit, backend, boxnet, data, losses, metrics, router, run, schedule
from rg.io import DATA, RUNS, read, rows, write, write_rows
from rg.stages import pool

ROOT = Path(__file__).resolve().parents[1]


class TinyTokenizer:
    def encode(self, text, **kwargs):
        return text.split()


def answer(problem, s, split, arm):
    i = int(problem["id"].split("-")[-1])
    if "gold" in problem:
        x = problem["gold"]
        final = x if s < (2 if i % 2 else 8) else x + 1
        return f"\\boxed{{{x}}}</think>\\boxed{{{final}}}", "stop"
    plan = boxnet.solve(problem)
    good = "<<<" + json.dumps(plan) + ">>>"
    bad = "<<<" + json.dumps([problem["initial"], problem["initial"]]) + ">>>"
    thought = f"Draw {s}. {bad} Is this valid? No. "
    if split.startswith("calib"):
        ok = s < 2
    elif split in ("pool", "extra", "rediagnose"):
        if i % 5 == 0:
            if s == 0:
                return thought + good + " Wait.</think>" + bad, "stop"
            if s == 1:
                steps = "\n".join(json.dumps(x) for x in plan)
                return thought + steps + " Thinking", "length"
            ok = False
        elif i % 5 == 2 and split != "rediagnose":
            return "No plan.</think>" + bad, "stop"
        elif i % 5 == 4:
            if s == 0:
                return thought + good, "length"
            ok = False
        else:
            ok = i % 5 == 3 or s < 3
    elif split.startswith("teacher"):
        ok = s < 3
    elif split == "test" and i % 5 == 0 and s == 0:
        return thought + good + " Hmm", "length"
    else:
        ok = s < (3 if arm.startswith("soup") else 2)
    return thought + (good if ok else bad) + "</think>" + (good if ok else bad), "stop"


def fake_rollout(task, path, output, model, adapter, k, seed, limit, options):
    split = path.name.split(".")[0]
    arm = output.name.removesuffix(f"_{split}.traces.jsonl")
    if split in ("test", "retention", "long"):
        assert (RUNS / "S8" / "choice.json").is_file()
    if arm.startswith("soup"):
        assert Path(adapter).name == "soup"
    if arm.startswith(("sequential", "baked_A")):
        assert "baked_" in model and adapter is None
    if arm == "base2":
        assert seed != 1
    if split == "long":
        assert limit == 8192
    result = []
    for problem in rows(path):
        prompt = problem["question"] if task == "gsm8k" else boxnet.prompt(problem)
        for s in range(k):
            text, stop = answer(problem, s, split, arm)
            n = 700 if arm.startswith("soup_0.7") else 1000
            result.append(dict(id=problem["id"], sample=s, prompt=prompt, text=text,
                               finish_reason=stop, n_tokens=n))
    write_rows(output, result)
    return 1000


def fake_gsm(name, spec):
    target = DATA / f"gsm_{name}.jsonl"
    if not target.exists():
        data.save_split(target, [dict(id=f"gsm-{name}-{i}", question=f"Problem {i}", gold=i,
                                      solution=f"The result is {i}\n#### {i}") for i in range(spec["n"])])
    return rows(target)


def fake_train(model, dataset, out, lr, rank, max_len):
    assert rows(dataset)
    if dataset.stem in ("R", "D"):
        assert rank == 32
    if dataset.stem == "B2":
        assert "baked_A" in model
    write(out / "train_summary.json", dict(first_loss=1, last_loss=0.7, steps=3, planned=3,
                                           dropped_too_long=0, nan=False))


def fake_merge(model, adapters, out, weight=None):
    result = out if weight is None else out / "soup"
    result.mkdir(parents=True, exist_ok=True)
    return result


@pytest.fixture()
def experiment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(ROOT / "config.yaml", "config.yaml")
    monkeypatch.setattr(backend, "preflight", data.prepare)
    monkeypatch.setattr(backend, "tokenizer", lambda _: TinyTokenizer())
    monkeypatch.setattr(backend, "rollout", fake_rollout)
    monkeypatch.setattr(backend, "train", fake_train)
    monkeypatch.setattr(backend, "merge", fake_merge)
    monkeypatch.setattr(data, "gsm_split", fake_gsm)
    monkeypatch.setattr(losses, "compute", lambda base, ps: [
        {"id": p["id"], "clean": 0.5, "wrong": 1.5} for p in ps])
    monkeypatch.setattr(router, "features", lambda base, prompts: {
        pid: [len(pr), len(set(pr))] for pid, pr in prompts.items()})
    return yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))


def vote(disagree=()):
    sheet = RUNS / "S4" / "audit.csv"
    with sheet.open(newline="", encoding="utf-8") as f:
        table = list(csv.reader(f))
    assert len(table) == 51
    assert len({tuple(r[1:3]) for r in table[1:]}) == 50
    assert sum(r[3] == "random" for r in table[1:]) == 10
    for i, row in enumerate(table[1:], 1):
        row[5] = "n" if i in disagree else "y"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(table)
    return sheet.read_bytes()


def test_pipeline(experiment, capsys, monkeypatch):
    with pytest.raises(RuntimeError, match="requires S0"):
        run.run_stage("S3")
    assert run.run_stage("S0") and run.run_stage("S1")
    capsys.readouterr()
    run.main(["next"])
    assert capsys.readouterr().out == "python -m rg.run S2\n"
    for stage in ("S2", "S3", "S4"):
        assert run.run_stage(stage)
    assert run.status()["S4"]["state"] == "waiting_human"
    assert run.next_command(run.status()) == "python -m rg.run S5"
    assert run.run_stage("S5")
    assert run.next_command(run.status()) == "WAIT FOR HUMAN"
    assert not (DATA / "box_test.jsonl").exists()
    with pytest.raises(RuntimeError, match="requires S4"):
        run.run_stage("S6")
    before = vote([1, 2, 50])
    assert run.next_command(run.status()) == "python -m rg.run S4"
    assert run.run_stage("S4")
    assert (RUNS / "S4" / "audit.csv").read_bytes() == before
    for stage in ("S6", "S7", "S8"):
        assert run.run_stage(stage)
    assert not (DATA / "box_test.jsonl").exists()
    assert not (DATA / "gsm_retention.jsonl").exists()
    assert read(RUNS / "S8" / "choice.json")["weight"] == 0.7
    assert run.run_stage("S9")
    with monkeypatch.context() as m:
        m.setattr(backend, "rollout", lambda *a: pytest.fail("S10 generated new samples"))
        assert run.run_stage("S10")
    for stage in ("S11", "S12", "S13"):
        assert run.run_stage(stage)
    assert run.next_command(run.status()) == "FINISHED"
    assert all(r["state"] == "done" for r in run.status().values())
    problems, _, labels, groups = pool()
    nearly = problems[0]["id"]
    assert groups[nearly] == "nearly"
    assert sum(t["label"].startswith("lost") for t in labels if t["id"] == nearly) == 2
    assert nearly in {r["id"] for r in rows(RUNS / "train" / "A.sources.jsonl")}
    for name in ("A", "B", "R", "D", "B2"):
        sources = rows(RUNS / "train" / f"{name}.sources.jsonl")
        records = rows(RUNS / "train" / f"{name}.jsonl")
        assert all(groups[r["id"]] != "never" for r in sources)
        assert all(set(r) == {"prompt", "target"} for r in records)
        assert sum(r["n_tokens"] for r in sources) >= experiment["budget_tokens"][name]
    data.assert_disjoint([rows(p) for p in DATA.glob("box_*.jsonl")])
    report = (RUNS / "REPORT.md").read_text(encoding="utf-8")
    assert report.count("\n## ") == 7
    assert "upper limit, inflated by sampling noise" in report
    assert "37/40" not in report and "38/40" in report
    assert "150 held-out puzzles" in report
    assert read(RUNS / "results.json")["verdicts"]["H3"] == "supported"
    assert read(RUNS / "S9" / "long.json")["recovered"] == 6
    assert run.run_stage("S13")  # completed stage is idempotent


def test_s6_b_uses_four_shortest_distinct_candidates_before_repeating(tmp_path, monkeypatch):
    from rg import training

    monkeypatch.chdir(tmp_path)
    labels = [dict(id="q", sample=i, label="solved", text=str(i), n_tokens=i + 1,
                   n_wrong_before=0) for i in range(5)]
    labels.append(dict(id="q", sample=5, label="not_found", text="x", n_tokens=1,
                       n_wrong_before=0))
    for name, cap in (("B", 4), ("B2", 3), ("R", 3), ("D", 4)):
        info = training.build(name, labels, {"q": "sometimes"}, {"q": "prompt"}, 100)
        assert info["traces"] == cap and info["rows"] > cap
        if name in ("B", "B2"):
            targets = {r["target"] for r in rows(training.TRAIN / f"{name}.jsonl")}
            assert targets == {str(i) for i in range(cap)}


def test_write_once_and_capacity_at_level_one(experiment):
    data.prepare(experiment)
    for split in ("pool", "val", "extra", "test"):
        data.box_split(split, 1, experiment["splits"][split])
    target = DATA / "box_pool.jsonl"
    with pytest.raises(FileExistsError):
        data.save_split(target, [])
    data.assert_disjoint([rows(p) for p in DATA.glob("box_*.jsonl")])
    with pytest.raises(ValueError, match="duplicate puzzle"):
        data.assert_disjoint([rows(target)] * 2)


def test_recovery_and_frozen_config(experiment, monkeypatch):
    assert run.run_stage("S0")
    with monkeypatch.context() as m:
        m.setattr(backend, "rollout", lambda *args: (_ for _ in ()).throw(RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            run.run_stage("S1")
    assert run.next_command(run.status()).startswith("ESCALATE:")
    assert run.run_stage("S1", {"max_num_seqs": 16})
    assert run.run_stage("S2")
    run.freeze()
    with Path("config.yaml").open("a") as f:
        f.write("\nmax_tokens: 9999\n")
    with pytest.raises(ValueError, match="changed since S3"):
        run.run_stage("S3")


def test_no_implicit_disagreement_pass(experiment):
    problems = boxnet.generate(3, 40, 100)
    write_rows("pool.problems.jsonl", problems)
    fake_rollout("boxnet", Path("pool.problems.jsonl"), Path("base_pool.traces.jsonl"), None,
                 None, 8, 1, 4096, {})
    from rg.relabel import relabel
    labs, _ = relabel("boxnet", problems, rows("base_pool.traces.jsonl"), TinyTokenizer())
    assert audit.review(problems, labs)[0] == "WAIT"
    vote([49, 50])
    assert audit.review(problems, labs)[0] == "FAIL"
    assert len(read(RUNS / "S4" / "summary.json")["disagreements"]) == 2


def test_budget_and_tie_rules(experiment):
    plan = schedule.plan(experiment, 200, 80, 4096, 50)
    assert plan["cuts"] == ["S12", "S11", "retention_A_B", "planted_150"]
    assert schedule.plan(experiment, 200, 80, 700, 1000)["cuts"] == []
    scores = {w: dict(acc=a, tokens_per_correct=t, correct=1) for w, a, t in [
        (0.5, 0.60, 300), (0.7, 0.58, 200), (1, 0.57, 100)]}
    assert metrics.choose_soup(scores) == 0.7


def test_smoke_retries_switch_model_and_extend_pool(experiment, monkeypatch):
    calls = []

    def scripted(task, path, output, model, adapter, k, seed, limit, options):
        speed = fake_rollout(task, path, output, model, adapter, k, seed, limit, options)
        split = path.name.split(".")[0]
        calls.append((split, model, limit))
        traces = rows(output)
        if split == "smoke2" and model == experiment["model"]:
            for t in traces:
                t.update(finish_reason="length", text="unfinished")
        elif split.startswith("calib") and model == experiment["model"]:
            ps = {p["id"]: p for p in rows(path)}
            for t in traces:
                t["text"] = "</think>" + json.dumps(boxnet.solve(ps[t["id"]]))
        elif split == "pool":
            for t in traces:
                t.update(text="none</think>", finish_reason="stop")
        write_rows(output, traces)
        return speed

    monkeypatch.setattr(backend, "rollout", scripted)
    for stage in ("S0", "S1", "S2", "S3"):
        assert run.run_stage(stage)
    assert [(s, n) for s, m, n in calls[:3]] == [("smoke2", 4096), ("smoke2", 6144), ("smoke1", 6144)]
    assert read(RUNS / "config.json")["model"] == "Qwen/Qwen3-0.6B"
    assert len(pool()[0]) == 400
    assert sum(split == "extra" for split, _, _ in calls) == 1


def test_training_retries_and_half_budget(experiment, monkeypatch):
    from rg.stages import Experiment
    from rg.training import TRAIN

    write(RUNS / "S3" / "schedule.json", {"cuts": []})
    data.box_split("val", 2, {"n": 5, "seed": 88})
    for name in ("A", "B", "R"):
        write_rows(TRAIN / f"{name}.jsonl", [dict(prompt="p", target="t")] * 4)
        write_rows(TRAIN / f"{name}.sources.jsonl", [dict(id="q", samples=[1],
                   n_tokens=experiment["budget_tokens"][name] // 4)] * 4)
    attempts = []

    def flaky_train(model, dataset, out, lr, rank, max_len):
        fake_train(model, dataset, out, lr, rank, max_len)
        attempts.append((out.name, lr, len(rows(dataset))))
        path = out / "train_summary.json"
        if out.name == "A":
            write(path, dict(read(path), nan=True))
        if out.name == "B":
            write(path, dict(read(path), steps=1))

    def broken_format(task, path, output, *args):
        speed = fake_rollout(task, path, output, *args)
        if output.name == "A_val.traces.jsonl":
            write_rows(output, [dict(t, text="no answer</think>") for t in rows(output)])
        return speed

    monkeypatch.setattr(backend, "train", flaky_train)
    monkeypatch.setattr(backend, "rollout", broken_format)
    options = dict(max_len=4096, gpu_mem=0.8, max_num_seqs=12)
    assert Experiment("S7", experiment, options).S7()[0] == "PASS"
    assert Experiment("S8", experiment, options).S8()[0] == "PASS"
    assert ("A_low", 5e-5, 4) in attempts
    assert ("B_retry", 1e-4, 4) in attempts
    assert ("A_half", 1e-4, 2) in attempts
    assert read(RUNS / "S8" / "choice.json")["adapters"]["A"].endswith("A_half")
    count = len(attempts)
    assert Experiment("S8", experiment, options).S8()[0] == "PASS"
    assert len(attempts) == count


def test_teacher_forcing_targets_and_truncation():
    import random
    from rg import gsm8k, training
    from rg.relabel import relabel

    question = {"id": "q", "gold": 1200, "solution": "1200 plus 0 gives $1,200.\n#### 1200"}
    wrong = int(gsm8k.wrong_answer(1200, random.Random(4)))
    clean, changed = losses.targets(question, 4)
    assert clean == "1200 plus 0 gives $1,200.\n\\boxed{1200}"
    assert changed == "1200 plus 0 gives $" + f"{wrong}.\n\\boxed{{{wrong}}}"
    text = r"guess \boxed{1200} then wait"
    trace = dict(id="q", sample=0, prompt="ask", text=text, finish_reason="length", n_tokens=8)
    r = relabel("gsm8k", [question], [trace], TinyTokenizer())[0][0]
    assert r["candidate_values"] == [1200] and r["final_value"] is None
    assert r["first_ok_tok"] == 2 and r["first_ok_plan"] is None
    assert list(training.dropped([dict(prompt="ask", target="very long")],
                                 [{"id": "q"}], TinyTokenizer(), 3))[0]["tokens"] == 4


def test_probe_counts_earlier_successes(experiment, monkeypatch):
    from rg import probe

    p = boxnet.generate(2, 1, 99)[0]
    traces = [dict(id=p["id"], sample=i, prompt="ask", text="a b c d", label="not_found")
              for i in range(100)]

    class Tokenizer(TinyTokenizer):
        def decode(self, ids):
            return " ".join(ids)

    def fake_generate(model, prompts, options):
        assert len(prompts) == 400
        assert prompts[0] == "aska\n</think>\n\n"
        return [json.dumps(boxnet.solve(p)) if i % 4 == 0 and i < 60 else "none" for i in range(400)]

    monkeypatch.setattr(probe, "generate", fake_generate)
    result = probe.early_exit("model", [p], traces, traces, Tokenizer(), {})
    assert result == {"earlier_only": 15, "n": 100, "threshold_met": True}


def test_dual_gpu_pipeline(experiment, monkeypatch):
    import threading

    from rg import stages
    from tools import dual_gpu as dual

    monkeypatch.setattr(stages, "Experiment", dual.DualExperiment)
    original_train = backend.train
    barrier = threading.Barrier(2, timeout=10)
    slots = {}
    lock = threading.Lock()

    def train(model, dataset, out, lr, rank, max_len):
        if out.name in ("A", "B"):
            with lock:
                slots[out.name] = dual.SLOT.get()
            barrier.wait()
        return original_train(model, dataset, out, lr, rank, max_len)

    monkeypatch.setattr(backend, "train", train)
    for stage in ("S0", "S1", "S2", "S3", "S4", "S5"):
        assert run.run_stage(stage)
    assert run.next_command(run.status()) == "WAIT FOR HUMAN"
    vote()
    for stage in ("S4", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13"):
        assert run.run_stage(stage)
    assert slots == {"A": 0, "B": 1}
    assert run.next_command(run.status()) == "FINISHED"
