"""GSM8K planted-label test. Traces do not depend on the label, so one set of rollouts serves every planting."""
import numpy as np, random
from .gsm8k import wrong_answer
from .label import group

RULES = ["random", "wrong_now", "high_loss", "trace"]


def simulate(gold, trace_vals, final_vals, loss_clean, loss_wrong, rate=0.10, top=0.20, reps=1000, seed=0):
    """gold[i]; trace_vals[i][j] = list of candidate values in sample j; final_vals[i][j] = final value or None.
    loss_wrong[i] is the loss with the answer replaced by wrong_answer(gold[i], Random(i))."""
    n, N = len(gold), round(top * len(gold))
    wrong = [wrong_answer(g, random.Random(i)) for i, g in enumerate(gold)]
    def labs(i, g): return ["solved" if f == g else ("lost_overwritten" if g in t else "not_found") for t, f in zip(trace_vals[i], final_vals[i])]
    G = [[group(labs(i, g)) for i, g in enumerate(w)] for w in (gold, wrong)]
    acc = [[np.mean([f == g for f in final_vals[i]]) for i, g in enumerate(w)] for w in (gold, wrong)]
    hard = np.array([g != "solved" for g in G[0]])
    res = {r: [] for r in RULES}
    for rep in range(reps):
        rg = np.random.default_rng(seed + rep); z = np.zeros(n, int); z[rg.permutation(n)[:round(rate * n)]] = 1
        u = rg.random(n); I = np.arange(n)
        score = {"random": u, "wrong_now": (np.array(acc)[z, I] < 0.5) + u,
                 "high_loss": np.where(z == 1, loss_wrong, loss_clean),
                 "trace": np.array([G[z[i]][i] in ("nearly", "sometimes") for i in I]) + u}
        for r in RULES:
            s = score[r]; k = np.argsort(-s, kind="stable")[:N]
            if r in ("wrong_now", "trace"): k = k[s[k] >= 1]           # never pad with examples the rule rejects
            c = z[k] == 0
            res[r].append([len(k), z[k].mean() if len(k) else 0.0, (hard[k] & c).sum() / max(1, (hard & (z == 0)).sum())])
    return {r: {m: [float(np.mean(x)), *np.percentile(x, [2.5, 97.5]).tolist()]
                for m, x in zip(("n_picked", "planted_share", "hard_recall"), np.array(v).T)} for r, v in res.items()}
