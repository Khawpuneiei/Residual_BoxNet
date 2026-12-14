import json, random, numpy as np
from rg import boxnet as bx, gsm8k as gs, gates, label, planted, sftdata, stats


def test_generator_and_solver():
    seen = set()
    for lv in bx.LEVELS:
        ps = bx.generate(lv, 40, seed=lv, exclude=seen)
        assert len({bx.key(p) for p in ps}) == 40
        for p in ps: assert bx.check(p, bx.solve(p)) == (True, "ok")
    a = bx.generate(4, 50, 1); b = bx.generate(4, 50, 2, exclude={bx.key(p) for p in a})
    assert not {bx.key(p) for p in a} & {bx.key(p) for p in b}


def test_checker_rejects():
    p = {"rows": 2, "cols": 3, "initial": {"box1": "C1,1", "box2": "C2,2"}, "goal": {"box1": "C1,3", "box2": "C2,1"}}
    good = [p["initial"], {"box1": "C1,2", "box2": "C2,1"}, p["goal"]]
    assert bx.check(p, good)[0]
    assert bx.check(p, [p["initial"], p["goal"]])[1] == "not_adjacent"
    assert bx.check(p, good[1:])[1] == "wrong_start"
    assert bx.check(p, good[:-1])[1] == "wrong_goal"
    assert bx.check(p, [p["initial"], {"box1": "C1,2"}, p["goal"]])[1] == "wrong_boxes"
    q = {"rows": 1, "cols": 3, "initial": {"box1": "C1,1", "box2": "C1,2"}, "goal": {"box1": "C1,2", "box2": "C1,3"}}
    both = [{"box1": "C1,1", "box2": "C1,1"}, {"box1": "C1,2", "box2": "C1,2"}]
    q2 = dict(q, initial=both[0], goal=both[1])
    assert bx.check(q2, both)[1] == "two_left_same_cell"


def mk(p, wrong=False):
    s = bx.solve(p)
    return json.dumps(s[:1] + s[-1:] if wrong else s)


def test_trace_labels():
    p = bx.generate(5, 1, 3)[0]
    while len(bx.solve(p)) < 3: p = bx.generate(5, 1, random.randrange(10**6))[0]
    ok, bad = f"<<<{mk(p)}>>>", f"<<<{mk(p, True)}>>>"
    L = lambda t, f="stop": label.label_trace("boxnet", p, t, f)
    assert L(f"<think>\n{bad} wait {ok}\n</think>\n\n{ok}")["label"] == "solved"
    assert L(f"<think>\n{ok} wait, let me check {bad}\n</think>\n\n{bad}")["label"] == "lost_overwritten"
    r = L(f"<think>\n{ok} wait, let me check again", "length"); assert r["label"] == "lost_truncated" and r["truncated"]
    assert L(f"<think>\n{bad}\n</think>\n\n{bad}")["label"] == "not_found"
    steps = "\n".join(f"Step {i}: {json.dumps(s)}" for i, s in enumerate(bx.solve(p)))
    r = L(f"<think>\n{steps}\nhmm, not sure", "length"); assert r["label"] == "lost_truncated" and r["first_ok_how"] == "steps"
    assert L(f"<think>\n{str(bx.solve(p))} hmm", "length")["label"] == "lost_truncated"      # python quotes
    half = mk(p)[:-20]; assert L(f"<think>\n<<<{half}", "length")["label"] == "not_found"     # cut mid-plan


def test_prompt_is_not_an_answer():
    for p in bx.generate(4, 20, 9): assert not any(c["ok"] for c in bx.extract(p, bx.prompt(p)))


def test_groups():
    s, l, n = "solved", "lost_truncated", "not_found"
    assert label.group([s] * 7 + [n]) == "solved" and label.group([s] * 4 + [l] * 2 + [n] * 2) == "nearly"
    assert label.group([s] + [n] * 7) == "sometimes" and label.group([l] + [n] * 7) == "unclear" and label.group([n] * 8) == "never"
    assert label.group([s] * 4) == "solved" and label.group([s] * 3 + [n]) == "sometimes" and label.group([l] + [n] * 3) == "nearly"


def test_gsm8k():
    assert [c["value"] for c in gs.extract(r"so 5*3=15. \boxed{1,234} then the answer is $72.50")] == [1234, 72.5]
    assert gs.extract("we have 15 apples and 3 pears") == []
    p = {"gold": 72.0}; L = lambda t, f="stop", g=None: label.label_trace("gsm8k", p, t, f, g)["label"]
    assert L(r"<think>\boxed{72} wait \boxed{70}</think> \boxed{70}") == "lost_overwritten"
    assert L(r"<think>\boxed{70}</think> \boxed{72}") == "solved" and L(r"<think>\boxed{72}</think> \boxed{72}", g=71.0) == "not_found"
    for i in range(300): assert gs.wrong_answer(float(i), random.Random(i)) not in (float(i),)


def test_targets():
    p = bx.generate(4, 1, 5)[0]; ok = f"<<<{mk(p)}>>>"; t = f"<think>\n{ok} wait, let me check\n" * 1 + "x" * 500
    r = label.label_trace("boxnet", p, t, "length")
    tr = {"id": p["id"], "text": t, "n_tokens": 400, "first_ok_plan": bx.solve(p), **r}
    for tgt in [sftdata.stop_target(tr)]:
        q = label.label_trace("boxnet", p, tgt, "stop"); assert q["label"] == "solved" and tgt.count("<<<") == tgt.count(">>>") and len(tgt) < len(t) + 400
    rows = sftdata.build([tr], {p["id"]: "nearly"}, "A", 2000, 0); assert rows and sum(x["n_tokens"] for x in rows) >= 2000
    assert sftdata.build([tr], {p["id"]: "never"}, "A", 2000, 0) == []


def test_stats():
    g = np.random.default_rng(0); a = g.random((150, 4)) < 0.4; b = g.random((150, 4)) < 0.6; t = np.full((150, 4), 1000.0)
    r = stats.paired(a, b, t, t * 0.5, reps=2000); assert r["acc_ci"][0] > 0 and r["tpc_ci"][1] < 1
    assert stats.changed([[1, 1, 1, 0], [0] * 4], [[0] * 4, [1] * 4]) == {"newly_solved": 1, "newly_broken": 1}


def test_planted():
    g = np.random.default_rng(1); gold = [float(x) for x in g.integers(10, 99, 300)]; p = np.where(g.random(300) < 0.15, 0.4, 0.97)
    fin = [[y if g.random() < q else y + 1000 for _ in range(8)] for y, q in zip(gold, p)]
    tv = [[[f] for f in r] for r in fin]; lc = g.normal(0.4, 0.1, 300) + (p < 0.5) * 0.1
    out = planted.simulate(gold, tv, fin, lc, lc + 0.15, reps=200)
    assert abs(out["random"]["planted_share"][0] - 0.10) < 0.02 and out["trace"]["planted_share"][0] < 0.03 < out["wrong_now"]["planted_share"][0]


def test_gates():
    assert gates.g2_level({1: .9, 2: .7, 3: .45, 4: .3}) == ("PASS", "use level 3")
    assert gates.g2_level({1: .9, 2: .8})[1].startswith("A3") and gates.g3_phenomenon({"nearly": 12, "sometimes": 60}, 200)[0] == "EXTEND"
    assert gates.g3_phenomenon({"nearly": 4, "sometimes": 60}, 400)[1].startswith("A6") and gates.g4_audit(36, 40, 10, 10)[0] == "PASS" and gates.g4_audit(36, 40, 8, 10)[0] == "FAIL"
    assert gates.g5_training(1.0, .6, False, 10, 10)[0] == "PASS" and gates.g6_val(.4, .25, .9, .9)[0] == "WARN"
