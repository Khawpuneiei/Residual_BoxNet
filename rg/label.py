"""Turn traces into labels. Rules only."""
from . import boxnet, gsm8k

END = "</think>"


def label_trace(task, problem, text, finish_reason, given=None):
    """finish_reason is 'stop' or 'length'. given overrides the GSM8K gold (used for planted labels)."""
    cut = text.rfind(END)
    think, final = (text, "") if cut < 0 else (text[:cut], text[cut + len(END):])
    if task == "boxnet":
        cands = boxnet.extract(problem, think)
        fin = boxnet.extract(problem, final)
        ok_final = bool(fin) and fin[-1]["ok"]
    else:
        g = problem["gold"] if given is None else given
        cands = gsm8k.extract(think)
        for c in cands: c["ok"] = c["value"] == g
        fin = gsm8k.extract(final)
        ok_final = bool(fin) and fin[-1]["value"] == g
    good = [c for c in cands if c["ok"]]
    if ok_final: lab = "solved"
    elif good: lab = "lost_truncated" if cut < 0 else "lost_overwritten"
    else: lab = "not_found"
    return {"label": lab, "n_cands": len(cands), "n_wrong_before": next((i for i, c in enumerate(cands) if c["ok"]), len(cands)),
            "first_ok_end": good[0]["end"] if good else None, "first_ok_how": good[0].get("how") if good else None,
            "has_final": bool(fin), "truncated": finish_reason == "length" or cut < 0}


def group(labels):
    """Labels of all samples of one problem -> solved / nearly / sometimes / unclear / never."""
    k = len(labels)
    ok, lost = sum(l == "solved" for l in labels), sum(l.startswith("lost") for l in labels)
    if ok >= round(0.875 * k): return "solved"                # 7 of 8, 4 of 4
    if lost >= max(1, round(0.25 * k)): return "nearly"       # 2 of 8, 1 of 4
    if ok >= 1: return "sometimes"
    return "unclear" if lost else "never"
