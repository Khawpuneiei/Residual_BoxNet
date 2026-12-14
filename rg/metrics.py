"""Paired comparisons require identical problem and draw order."""
from collections import defaultdict

import numpy as np

from . import stats
from .io import key


def arrays(labels):
    per = defaultdict(list)
    for row in sorted(labels, key=key):
        per[row["id"]].append(row)
    ok = np.array([[t["label"] == "solved" for t in ts] for ts in per.values()])
    tokens = np.array([[t["n_tokens"] for t in ts] for ts in per.values()])
    return ok, tokens


def describe(labels):
    ok, tokens = arrays(labels)
    n = len(labels)
    return {**stats.summary(ok, tokens), "traces": n, "puzzles": len(ok),
            "final_rate": sum(t["has_final"] for t in labels) / n,
            "lost_rate": sum(t["label"].startswith("lost") for t in labels) / n,
            "limit_rate": sum(t["finish_reason"] == "length" for t in labels) / n,
            "correct": int(ok.sum())}


def compare(reference, arm):
    if sorted(map(key, reference)) != sorted(map(key, arm)):
        raise ValueError("unpaired samples")
    a, ta = arrays(reference)
    b, tb = arrays(arm)
    return {**stats.changed(a, b), **stats.paired(a, b, ta, tb)}


def choose_soup(scores):
    best = max(m["acc"] for m in scores.values())
    eligible = [w for w, m in scores.items() if m["acc"] >= best - 0.02 - 1e-12]
    def rank(weight):
        m = scores[weight]
        tpc = m["tokens_per_correct"] if m["correct"] else float("inf")
        return tpc, -m["acc"], float(weight)
    return min(eligible, key=rank)
