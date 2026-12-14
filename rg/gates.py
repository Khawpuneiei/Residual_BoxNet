"""Every go / no-go decision. Each gate returns (status, action). The runner only follows the action."""


def g1_smoke(finished, with_final_plan):
    if finished < 5: return "FAIL", "A1: raise max_tokens to 6144 once; if it fails again, use level 1"
    r = with_final_plan / finished
    return ("PASS", "go to calibration") if r >= 0.80 else ("FAIL", "A2: escalate, prompt or parser problem")


def g2_level(acc_by_level):
    """Pick the level whose accuracy is in 0.25-0.60 and closest to 0.40."""
    ok = {l: a for l, a in acc_by_level.items() if 0.25 <= a <= 0.60}
    if ok: return "PASS", f"use level {min(ok, key=lambda l: abs(ok[l] - 0.40))}"
    if all(a > 0.60 for a in acc_by_level.values()): return "FAIL", "A3: too easy, switch model to Qwen/Qwen3-0.6B and recalibrate"
    if all(a < 0.25 for a in acc_by_level.values()): return "FAIL", "A4: too hard at every level, escalate"
    return "PASS", f"use level {min(acc_by_level, key=lambda l: abs(acc_by_level[l] - 0.40))} (outside the window, note it in the report)"


def g3_phenomenon(counts, pool):
    """counts = number of problems per group."""
    near, some = counts.get("nearly", 0), counts.get("sometimes", 0)
    if near >= 30 and some >= 30: return "PASS", "make the audit sheet and STOP for the human"
    if pool < 400: return "EXTEND", "A5: add 200 pool puzzles, same level, then run g3 again"
    if near < 10: return "FAIL", "A6: overthinking is rare here; run the early-exit probe, then escalate with the numbers"
    if some < 10: return "FAIL", "A7: too few learnable puzzles for adapter B; escalate"
    return "PASS", "continue, but mark the run as low-data in the report"


def g4_audit(agree_suspicious, n_suspicious, agree_random, n_random):
    if n_suspicious < 40 or n_random < 10: return "WAIT", "the human has not finished the audit"
    if agree_random >= 9 and agree_suspicious >= 0.85 * n_suspicious: return "PASS", "labels are frozen; build training data"
    return "FAIL", "A8: escalate with the disagreeing traces; fix the parser, relabel, new audit sample"


def g5_training(first_loss, last_loss, nan, steps, planned):
    if nan: return "FAIL", "A9: rerun once with lr 5e-5; if NaN again, escalate"
    if steps < planned: return "RESUME", "A10: resume from the last checkpoint"
    if last_loss > first_loss: return "FAIL", "A11: escalate, loss went up"
    return "PASS", "evaluate this adapter on val"


def g6_val(base_acc, acc, base_final_rate, final_rate):
    if final_rate < base_final_rate - 0.10: return "FAIL", "A12: adapter breaks the answer format; rerun once with half the token budget"
    if acc < base_acc - 0.10: return "WARN", "A13: keep it, do not tune further; report the drop"
    return "PASS", "run the test evaluation"
