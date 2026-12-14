"""Reusable stage operations. Separate paths keep all rejected attempts inspectable."""
import hashlib
import json

from . import backend, gates, metrics, relabel, training
from .io import RUNS, artifacts, read, rows, write, write_rows


def prompts(traces):
    result = {}
    for r in traces:
        if result.setdefault(r["id"], r["prompt"]) != r["prompt"]:
            raise ValueError(f"inconsistent prompt for {r['id']}")
    return result


def saved(stage, arm, split):
    traces, labels, groups, summary = artifacts(stage, arm, split)
    return rows(traces), rows(labels), read(groups), read(summary)


class GateFailure(RuntimeError):
    pass


class Workflow:
    def __init__(self, stage, cfg, options):
        self.stage = stage
        self.cfg, self.options = cfg, options
        self.base = cfg["model"]
        self.dir = RUNS / stage
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "events.json"
        self.events = read(self.log_path) if self.log_path.exists() else []
        self.cuts = read(RUNS / "S3" / "schedule.json")["cuts"] if int(stage[1:]) > 3 else []
        self.log("settings", ("INFO", json.dumps(options, sort_keys=True)))

    def log(self, name, decision):
        gate, action = decision
        event = {"name": name, "gate": gate, "action": action}
        if event not in self.events:
            self.events.append(event)
            write(self.log_path, self.events)
        print(name, gate, action, flush=True)
        return decision

    def roll(self, arm, split, problems, k, *, task="boxnet", model=None, adapter=None,
             seed=1, limit=None):
        model = str(model or self.base)
        limit = limit or self.cfg["max_tokens"]
        raw, labeled, grouped, summary = artifacts(self.stage, arm, split)
        source = self.dir / f"{split}.problems.jsonl"
        if source.exists():
            if rows(source) != problems:
                raise ValueError(f"problem order changed: {source}")
        else:
            write_rows(source, problems, exclusive=True)
        request = {"model": model, "adapter": str(adapter) if adapter else None, "task": task,
                   "seed": seed, "limit": limit, "k": k,
                   "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        spec = raw.with_suffix(".request.json")
        if not spec.exists():
            write(spec, request, exclusive=True)
        elif read(spec) != request:
            raise ValueError(f"incompatible rollout request: {raw}")
        if summary.exists():
            result = saved(self.stage, arm, split)
            for records in result[:2]:
                relabel.validate_samples(problems, records, k)
            return result
        speed = backend.rollout(task, source, raw, model, adapter, k, seed, limit, self.options)
        records = rows(raw)
        relabel.validate_samples(problems, records, k)
        labels, groups = relabel.relabel(task, problems, records, backend.tokenizer(model))
        measures = dict(metrics.describe(labels), tok_s=speed)
        write_rows(labeled, labels)
        write(grouped, groups)
        write(summary, measures)
        return records, labels, groups, measures

    def train(self, name, *, model=None, half=False):
        model = str(model or self.base)
        base = training.TRAIN / name
        records = rows(base.with_suffix(".jsonl"))
        sources = rows(base.with_suffix(".sources.jsonl"))
        budget = self.cfg["budget_tokens"][name] // 2 if half else None
        dataset, records, sources = training.prefix(name, records, sources, budget)
        tag = name + ("_half" if half else "")
        lr = self.cfg["lr"]
        lowered = resumed = False
        while True:
            attempt = tag + ("_low" if lowered else "") + ("_retry" if resumed else "")
            out = RUNS / "adapters" / attempt
            summary = out / "train_summary.json"
            accepted = out / "accepted.json"
            if accepted.exists():
                if not summary.exists():
                    raise ValueError(f"training summary missing for {attempt}")
                return out
            if not summary.exists():
                limits = self.options["max_len"]
                dropped = list(training.dropped(records, sources, backend.tokenizer(model), limits))
                write(out / "input.json", {"dropped": dropped, "model": model, "lr": lr,
                                           "max_len": limits, "rank": self.cfg["rank"][name],
                                           "dataset": str(dataset)})
                if len(dropped) == len(records):
                    raise GateFailure(f"{name}: all training examples exceed max_len")
                backend.train(model, dataset, out, lr, self.cfg["rank"][name], limits)
            try:
                info = read(summary)
            except json.JSONDecodeError:
                # A process can die inside the original trainer's non-atomic final write.
                summary.replace(out / "partial_summary.json")
                continue
            if info["dropped_too_long"] != len(read(out / "input.json")["dropped"]):
                raise ValueError(f"drop count mismatch for {attempt}")
            decision = gates.g5_training(**{k: info[k] for k in
                                       ("first_loss", "last_loss", "nan", "steps", "planned")})
            gate, action = self.log(f"G5 {attempt}", decision)
            if gate == "PASS":
                write(accepted, {"stage": self.stage, "attempt": attempt})
                return out
            if action.startswith("A9:") and not lowered:
                lowered, lr = True, 5e-5
            elif action.startswith("A10:") and not resumed:
                # Section 6 saves weights without optimizer state. Replay this seed from the start.
                resumed = True
            else:
                raise GateFailure(f"{attempt} {action}")

    def val(self, arm, problems, reference, *, adapter=None, model=None):
        result = self.roll(arm, "val", problems, self.cfg["k"]["val"],
                           adapter=adapter, model=model)[3]
        decision = gates.g6_val(reference["acc"], result["acc"],
                                reference["final_rate"], result["final_rate"])
        self.log(f"G6 {arm}", decision)
        return result, decision

    def test(self, arm, *, model=None, adapter=None):
        from .io import DATA
        k = self.cfg["k"]
        seed = 2 if arm == "base2" else 1
        self.roll(arm, "test", rows(DATA / "box_test.jsonl"), k["test"],
                  model=model, adapter=adapter, seed=seed)
        if arm not in ("A", "B") or "retention_A_B" not in self.cuts:
            self.roll(arm, "retention", rows(DATA / "gsm_retention.jsonl"), k["retention"],
                      task="gsm8k", model=model, adapter=adapter, seed=seed)
