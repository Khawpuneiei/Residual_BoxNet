"""Freeze the time cuts after measuring the pool, before looking at validation."""
def plan(cfg, pool_size, teachers, mean_tokens, speed):
    splits, k = cfg["splits"], cfg["k"]
    val = splits["val"]["n"] * k["val"]
    test = splits["test"]["n"] * k["test"]
    retention = cfg["gsm8k"]["retention"]["n"] * k["retention"]
    planted = cfg["gsm8k"]["planted"]["n"]
    sequential = pool_size * k["rediagnose"] + val + test + retention
    distill = teachers * k["teacher"] + val + test + retention
    remaining = (planted * k["planted"] + val * (4 + len(cfg["soup_weights"]))
                 + 6 * (test + retention) + min(30, splits["test"]["n"]) * k["test"]
                 + sequential + distill)
    reductions = [("S12", sequential), ("S11", distill), ("retention_A_B", 2 * retention),
                  ("planted_150", max(0, planted - 150) * k["planted"])]
    initial = remaining
    cuts = []
    if speed:
        for name, n in reductions:
            if remaining * mean_tokens / speed <= 30 * 3600:
                break
            if n:
                cuts.append(name)
                remaining -= n
    return {"mean_tokens": mean_tokens, "speed": speed, "traces_before": initial,
            "hours_before": initial * mean_tokens / speed / 3600 if speed else None,
            "hours_after": remaining * mean_tokens / speed / 3600 if speed else None, "cuts": cuts}
