"""Render the seven-part report, reading experiment artifacts only."""
from . import boxnet, label, metrics, planted, sftdata
from .io import RUNS, artifacts, read, rows, write, write_text

ARMS = [("S9", "base", "base"), ("S9", "base2", "base2"), ("S9", "A", "A"),
        ("S9", "B", "B"), ("S9", "R", "Random"), ("S9", "soup", "Soup"),
        ("S10", "router", "Router"), ("S11", "D", "Distill"),
        ("S12", "sequential", "Sequential")]


def pct(value):
    return f"{value:.1%}"


def ci(values, scale=1):
    return f"[{values[0] * scale:.2f}, {values[1] * scale:.2f}]"


def interval(values, scale):
    return f"{values[0] * scale:.2f} {ci(values[1:], scale)}"


def stops(ps, labels):
    wrong = total = 0
    for r in labels:
        if label.END not in r["text"]:
            continue
        think = r["text"].rsplit(label.END, 1)[0]
        candidates = boxnet.extract(ps[r["id"]], think)
        if not candidates:
            continue
        last = candidates[-1]
        tail = think[last["end"]:].strip().removeprefix(">>>").strip()
        if tail not in ("", sftdata.STOP.split(label.END)[0].strip()):
            continue
        total += 1
        wrong += int(not last["ok"])
    return {"wrong": wrong, "stops": total}


def verdict(has_data, supported):
    if not has_data:
        return "not enough data"
    return "supported" if supported else "not supported"


def hypotheses(h1, by_arm, h3):
    trace, loss = h1["trace"], h1["high_loss"]
    a = by_arm["A"]
    return {
        "H1": verdict(min(trace["n_picked"][0], loss["n_picked"][0]) > 0,
                      trace["planted_share"][2] < loss["planted_share"][1]),
        "H2": verdict(a["correct"] > 0 and by_arm["base"]["correct"] > 0,
                      a["tpc_ci"][1] < 1 and a["acc_diff"] >= -0.05 - 1e-12),
        "H3": verdict(bool(by_arm["R"]["traces"] and by_arm["soup"]["traces"]),
                      h3["acc_ci"][0] > 0),
    }


def issues(cuts):
    lines = []
    for i in range(13):
        path = RUNS / f"S{i}" / "events.json"
        if not path.exists():
            continue
        for e in read(path):
            if e["gate"] in ("FAIL", "EXTEND", "RESUME", "WARN", "ERROR", "INFO") or any(
                    s in e["action"] for s in ("low-data", "outside the window")):
                action = e["action"].replace(";", ",").replace("\n", " ")
                lines.append(f"- S{i} {e['name']} · {e['gate']} · {action}")
    for cut in cuts:
        lines.append(f"- The projected duration exceeded 30 hours. Applied reduction {cut}.")
    for path in sorted((RUNS / "adapters").glob("*/input.json")):
        info = read(path)
        dropped = info["dropped"]
        tag = path.parent.name
        lines.append(f"- {tag} dropped {len(dropped)} rows above {info['max_len']} tokens.")
        for d in dropped:
            lines.append(f"  - Row {d['row']} · {d['id']} · source draws {d['samples']} · {d['tokens']} tokens")
    return lines or ["No recorded exceptions."]


def generate():
    cfg = read(RUNS / "config.json")
    diag = read(RUNS / "S3" / "diagnosis.json")
    schedule = read(RUNS / "S3" / "schedule.json")
    audit = read(RUNS / "S4" / "summary.json")
    h1 = read(RUNS / "S5" / "planted.json")
    weight = read(RUNS / "S8" / "choice.json")["weight"]
    long = read(RUNS / "S9" / "long.json")
    route = read(RUNS / "S10" / "router.json")
    ps = {p["id"]: p for p in rows(RUNS / "S9" / "test.problems.jsonl")}
    labels, measures, table = {}, {}, []
    for stage, name, title in ARMS:
        if stage in schedule["cuts"]:
            table.append(f"| {title} | skipped | — | — | — | — | — | — |")
            continue
        _, path, _, summary = artifacts(stage, name, "test")
        labels[name] = rows(path)
        m = read(summary)
        m.update(metrics.compare(labels["base"], labels[name]))
        retention = artifacts(stage, name, "retention")[3]
        if retention.exists():
            m["retention"] = read(retention)["acc"]
        elif name not in ("A", "B", "router") or "retention_A_B" not in schedule["cuts"]:
            raise ValueError(f"missing retention for {name}")
        measures[name] = m
        acc = f"{pct(m['acc'])} ({ci(m['acc_ci'], 100)} pp)"
        tpc = f"{m['tokens_per_correct']:,.0f}" if m["correct"] else "undefined"
        gsm = pct(m["retention"]) if "retention" in m else "—"
        table.append(f"| {title} | {acc} | {m['newly_solved']} | {m['newly_broken']} | "
                     f"{tpc} | {pct(m['lost_rate'])} | {gsm} | {m.get('tok_s') or '—'} |")
    oracle = metrics.compare(labels["base"], rows(artifacts("S10", "oracle", "test")[1]))
    oracle.update(read(artifacts("S10", "oracle", "test")[3]))
    h3 = metrics.compare(labels["R"], labels["soup"])
    h2 = measures["A"]
    verdicts = hypotheses(h1, measures, h3)
    stop = {a: stops(ps, labels[a]) for a in ("base", "A")}
    write(RUNS / "results.json", {"verdicts": verdicts, "arms": measures, "H3": h3,
                                  "stops": stop, "oracle": oracle})
    counts = ", ".join(f"{name} {diag['counts'].get(name, 0)}" for name in
                       ("solved", "nearly", "sometimes", "unclear", "never"))
    n_planted = len(rows(RUNS / "S5" / "losses.jsonl"))
    intro = (f"H1 was {verdicts['H1']} for trace selection versus high loss. "
             f"H2 was {verdicts['H2']} for A versus base. The tokens-per-correct ratio was "
             f"{h2['tpc_ratio']:.3f} with a 95% interval of {ci(h2['tpc_ci'])} and accuracy "
             f"changed by {h2['acc_diff'] * 100:+.2f} points. H3 was {verdicts['H3']} for Soup "
             f"versus Random, with a change of {h3['acc_diff'] * 100:+.2f} points and a 95% "
             f"interval of {ci(h3['acc_ci'], 100)} points. An inconclusive difference does not establish equality.")
    lines = ["# Residual growth", "", "## 1. Answer", "", intro, "", "## 2. Diagnosis", "",
             f"Level {cfg['level']} had {diag['puzzles']} pool puzzles ({counts}). "
             f"{pct(diag['limit_rate'])} of {diag['traces']} traces hit the token limit. "
             f"Audit agreement was {audit['agree_suspicious']}/{audit['n_suspicious']} on suspicious "
             f"draws and {audit['agree_random']}/{audit['n_random']} on random draws.",
             "", "## 3. H1 and planted labels", "",
             f"Means and 95% intervals cover only where errors were planted within the fixed "
             f"{n_planted} GSM8K examples. They exclude uncertainty in which examples were drawn.", "",
             "| Rule | Planted share (%) | Picked | Hard recall (%) |", "|---|---|---|---|"]
    for name in planted.RULES:
        r = h1[name]
        lines.append(f"| {name} | {interval(r['planted_share'], 100)} | {interval(r['n_picked'], 1)} "
                     f"| {interval(r['hard_recall'], 100)} |")
    lines += ["", "## 4. Main results", "",
              f"Validation selected weight {weight} for each Soup component. Accuracy intervals give paired "
              "differences from base in percentage points. Newly solved and broken use a 75% success threshold. "
              "Lost rate counts both lost labels across all draws. Throughput is from the rollout heartbeat.", "",
              "| Arm | Accuracy (95% CI vs base) | Newly solved | Newly broken | Tokens per correct | Lost rate | GSM8K | Tokens/s |",
              "|---|---|---|---|---|---|---|---|", *table, "",
              f"Exploratory H4 compares Router and Soup. Router had five-fold accuracy {pct(route['cv_accuracy'])} "
              f"on eligible pool prompts against a majority rate of {pct(route['majority_rate'])}. "
              f"The oracle reached {pct(oracle['acc'])} (upper limit, inflated by sampling noise). "
              "Router and oracle reuse existing samples, so no generation rate is reported.", "",
              "## 5. Early stopping check", "",
              "A stop means the thinking block ended immediately after a candidate, allowing the training cue "
              "and delimiters. The checker scores that candidate."]
    for a, r in stop.items():
        lines.append(f"- {a} stopped on a wrong plan in {r['wrong']} of {r['stops']} stops.")
    lines += ["", f"On {long['puzzles']} puzzles at 8192 tokens, {long['recovered']} of {long['lost']} "
              "base draws labeled lost_truncated were solved on resampling at the same sample index.", "",
              "## 6. What went wrong", "", *issues(schedule["cuts"]), "",
              "## 7. Limits", "",
              f"One model ({cfg['model']}), one training seed, one puzzle family, {len(ps)} held-out "
              f"puzzles and a {cfg['max_tokens']}-token generation limit constrain interpretation. "
              "The checker sees only plans written out. The longer runs are fresh draws.", ""]
    write_text(RUNS / "REPORT.md", "\n".join(lines))
