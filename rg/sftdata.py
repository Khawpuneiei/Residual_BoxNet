"""Build training targets from traces."""
import json, random, re

STOP = "\n\nThis plan follows every rule, so I will answer now.\n</think>\n\n"


def stop_target(trace):
    """Adapter A: keep the trace up to its first correct plan, then answer at once."""
    p = trace["first_ok_plan"]
    head = trace["text"][:trace["first_ok_end"]]
    if head.count("<<<") > head.count(">>>"): head += ">>>"
    return head + STOP + "<<<" + json.dumps(p) + ">>>"


def build(traces, groups, kind, budget, seed, max_per_problem=3):
    """kind: 'A' (stop in time), 'B' (learn the skill), 'R' (random correct traces).
    Returns [{'id','target','n_tokens'}] with about `budget` tokens. n_tokens uses the trace's own token count ratio."""
    rng, per = random.Random(seed), {}
    for t in traces:
        g = groups[t["id"]]
        if kind == "A" and g == "nearly" and t["first_ok_end"]: tgt = stop_target(t)
        elif kind == "B" and g == "sometimes" and t["label"] == "solved": tgt = t["text"]
        elif kind == "R" and t["label"] == "solved": tgt = t["text"]
        else: continue
        n = max(1, round(t["n_tokens"] * len(tgt) / max(1, len(t["text"]))))
        per.setdefault(t["id"], []).append({"id": t["id"], "target": tgt, "n_tokens": n, "wrong_before": t["n_wrong_before"]})
    rows = []
    for v in per.values():
        rng.shuffle(v)
        if kind == "A": v.sort(key=lambda r: r["wrong_before"] == 0)   # first keep traces that also show a rejected wrong plan
        if kind == "B": v.sort(key=lambda r: r["n_tokens"])            # shortest correct traces
        rows += v[:max_per_problem]
    rng.shuffle(rows)
    if not rows: return []
    out, used = [], 0
    while used < budget:
        for r in rows:
            if used >= budget: break
            out.append(r); used += r["n_tokens"]
    return out
