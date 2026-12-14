"""Attach deterministic labels and token positions to a complete rollout."""
from collections import defaultdict

from . import boxnet, gsm8k, label
from .io import key


def relabel(task, problems, traces, tokenizer):
    if task not in ("boxnet", "gsm8k"):
        raise ValueError(task)
    ps = {p["id"]: p for p in problems}
    if len(ps) != len(problems) or len(set(map(key, traces))) != len(traces):
        raise ValueError("duplicate problem or trace")
    result, groups = [], defaultdict(list)
    for t in sorted(traces, key=key):
        p, text = ps[t["id"]], t["text"]
        info = label.label_trace(task, p, text, t["finish_reason"])
        end = info["first_ok_end"]
        think, sep, final = text.rpartition(label.END)
        if not sep:
            think, final = text, ""
        r = {k: v for k, v in t.items() if k != "prompt"}
        r.update(info, first_ok_plan=None, first_ok_tok=None)
        if end is not None:
            r["first_ok_tok"] = len(tokenizer.encode(text[:end], add_special_tokens=False))
            if task == "boxnet":
                r["first_ok_plan"] = next(c["plan"] for c in boxnet.extract(p, think) if c["ok"])
        if task == "gsm8k":
            r["candidate_values"] = [c["value"] for c in gsm8k.extract(think)]
            answers = gsm8k.extract(final)
            r["final_value"] = answers[-1]["value"] if answers else None
        result.append(r)
        groups[p["id"]].append(info["label"])
    if groups.keys() != ps.keys():
        raise ValueError("missing problem in rollout")
    return result, {pid: label.group(labs) for pid, labs in groups.items()}


def validate_samples(problems, traces, k):
    expected = {(p["id"], s) for p in problems for s in range(k)}
    if len(traces) != len(expected) or set(map(key, traces)) != expected:
        raise ValueError("missing, unexpected or duplicate (id, sample) in rollout")
