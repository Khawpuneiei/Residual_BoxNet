"""Metrics and paired bootstrap. Inputs are arrays of shape (problems, samples)."""
import numpy as np


def summary(ok, tokens):
    ok, tokens = np.asarray(ok, float), np.asarray(tokens, float)
    return {"acc": ok.mean(), "tokens_per_trace": tokens.mean(), "tokens_per_correct": tokens.sum() / max(1.0, ok.sum())}


def changed(base_ok, new_ok, need=0.75):
    """A problem counts as solved when at least `need` of its samples are correct."""
    b, n = np.asarray(base_ok, float).mean(1) >= need, np.asarray(new_ok, float).mean(1) >= need
    return {"newly_solved": int((~b & n).sum()), "newly_broken": int((b & ~n).sum())}


def paired(a_ok, b_ok, a_tok=None, b_tok=None, reps=10000, seed=0):
    """b minus a: accuracy difference, and the tokens-per-correct ratio b/a when tokens are given. 95% intervals."""
    a, b = np.asarray(a_ok, float), np.asarray(b_ok, float)
    assert len(a) == len(b), "same problems, same order"
    idx = np.random.default_rng(seed).integers(0, len(a), (reps, len(a)))
    d = b.mean(1) - a.mean(1); bd = d[idx].mean(1)
    out = {"acc_diff": d.mean(), "acc_ci": np.percentile(bd, [2.5, 97.5]).tolist()}
    if a_tok is not None:
        A, B, ta, tb = a.sum(1), b.sum(1), np.asarray(a_tok, float).sum(1), np.asarray(b_tok, float).sum(1)
        f = lambda i: (tb[i].sum(-1) / np.maximum(1, B[i].sum(-1))) / (ta[i].sum(-1) / np.maximum(1, A[i].sum(-1)))
        out["tpc_ratio"] = float(f(np.arange(len(a)))); out["tpc_ci"] = np.percentile(f(idx), [2.5, 97.5]).tolist()
    return out
