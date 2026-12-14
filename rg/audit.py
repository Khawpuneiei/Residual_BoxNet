"""Draw a reproducible audit, leaving human decisions intact on every retry."""
import csv
import io
import json
import random
import re

from . import boxnet, gates, label
from .io import RUNS, key, write, write_text

DIR = RUNS / "S4"
FIELDS = ["n", "id", "sample", "kind", "our_label", "human_agrees", "note"]
RULES = ("no_candidate", "overwritten", "near_limit", "wrong_claim", "steps")
CLAIM = re.compile(r"\b(valid|correct|works)\b", re.I)


def flags(problem, row):
    text = row["text"]
    think = text.rsplit(label.END, 1)[0]
    candidates = boxnet.extract(problem, think)
    return (
        not row["truncated"] and not candidates,
        row["label"] == "lost_overwritten",
        bool(row["truncated"] and candidates and len(text) - candidates[-1]["end"] <= 600),
        any(not c["ok"] and CLAIM.search(think[c["end"]:c["end"] + 300]) for c in candidates),
        row["first_ok_how"] == "steps",
    )


def select(problems, labels):
    rng = random.Random(7)
    ps = {p["id"]: p for p in problems}
    ordered = sorted(labels, key=key)
    if len(set(map(key, ordered))) != len(ordered):
        raise ValueError("duplicate audit candidates")
    rng.shuffle(ordered)
    pools = [[] for _ in RULES]
    for t in ordered:
        for pool, yes in zip(pools, flags(ps[t["id"]], t)):
            if yes:
                pool.append(t)
    # Match overlapping rules before reallocating an unfillable seat.
    assigned = {}

    def seat(i, visited):
        for t in pools[i]:
            k = key(t)
            if k in visited:
                continue
            visited.add(k)
            if k not in assigned or seat(assigned[k][0], visited):
                assigned[k] = (i, t)
                return True
        return False

    missing = [i for i in range(len(pools)) for _ in range(8) if not seat(i, set())]
    for i in missing:
        for offset in range(1, len(pools) + 1):
            if seat((i + offset) % len(pools), set()):
                break
        else:
            raise ValueError("fewer than 40 distinct suspicious traces")
    rest = [t for t in ordered if key(t) not in assigned]
    chosen = [(RULES[i], t) for i, t in sorted(assigned.values(), key=lambda pair: pair[0])]
    return chosen + [("random", t) for t in rng.sample(rest, 10)]


def render(problems, chosen):
    ps = {p["id"]: p for p in problems}
    doc = ["# Trace audit", "Fill in y or n under human_agrees in audit.csv. Keep identifiers unchanged."]
    records = []
    for n, (kind, t) in enumerate(chosen, 1):
        p = ps[t["id"]]
        text = t["text"]
        end = t["first_ok_end"]
        if end is None:
            excerpt = "No correct candidate detected during thinking."
        else:
            start = next(c["start"] for c in boxnet.extract(p, text[:end]) if c["ok"])
            excerpt = (text[max(0, start - 400):start] + "\n>>> FIRST CORRECT PLAN <<<\n"
                       + text[start:end] + "\n" + text[end:end + 400])
        doc += [f"## {n}. {p['id']} · sample {t['sample']} · {kind} · {t['label']}",
                "~~~~json\n" + json.dumps(p) + "\n~~~~", "~~~~text\n" + excerpt + "\n~~~~",
                "Last 600 characters", "~~~~text\n" + text[-600:] + "\n~~~~"]
        records.append([str(n), t["id"], str(t["sample"]), kind, t["label"]])
    return "\n\n".join(doc) + "\n", records


def review(problems, labels):
    md, expected = render(problems, select(problems, labels))
    sheet = DIR / "audit.csv"
    if not (DIR / "audit.md").exists():
        write_text(DIR / "audit.md", md, exclusive=True)
    elif (DIR / "audit.md").read_text(encoding="utf-8") != md:
        raise ValueError("audit.md conflicts with current traces")
    if not sheet.exists():
        buf = io.StringIO(newline="")
        writer = csv.writer(buf)
        writer.writerow(FIELDS)
        writer.writerows(r + ["", ""] for r in expected)
        write_text(sheet, buf.getvalue(), exclusive=True)
    with sheet.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        records = list(reader)
        if reader.fieldnames != FIELDS or [[r[k] for k in FIELDS[:5]] for r in records] != expected:
            raise ValueError("audit.csv identifiers or columns changed")
    votes = [r["human_agrees"].strip().lower() for r in records]
    if any(x not in ("", "y", "n") for x in votes):
        raise ValueError("human_agrees must be blank, y or n")
    counts = {}
    for name, part in [("suspicious", votes[:40]), ("random", votes[40:])]:
        counts[f"agree_{name}"] = part.count("y")
        counts[f"n_{name}"] = sum(bool(x) for x in part)
    disagreements = [r for r, x in zip(records, votes) if x == "n"]
    write(DIR / "summary.json", dict(counts, disagreements=disagreements))
    return gates.g4_audit(**counts)
