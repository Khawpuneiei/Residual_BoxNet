"""Build budgeted SFT files and preserve the origin of every training row."""
from collections import defaultdict

from . import sftdata
from .io import RUNS, write, write_rows

TRAIN = RUNS / "train"


def build(name, labels, groups, prompts, budget, seed=0):
    kind = {"D": "R", "B2": "B"}.get(name, name)
    candidates = [r for r in labels if groups[r["id"]] != "never"]
    selected = sftdata.build(candidates, groups, kind, budget, seed,
                             max_per_problem=4 if name in ("B", "D") else 3)
    if not selected:
        raise ValueError(f"no eligible training traces for {name}")
    origins = defaultdict(list)
    for r in candidates:
        if kind == "A":
            if not r["first_ok_end"]:
                continue
            target = sftdata.stop_target(r)
        else:
            target = r["text"]
        origins[r["id"], target].append(r["sample"])
    records, sources = [], []
    for s in selected:
        pid = s["id"]
        records.append({"prompt": prompts[pid], "target": s["target"]})
        sources.append({"id": pid, "samples": origins[pid, s["target"]], "n_tokens": s["n_tokens"]})
    # Identical targets for a puzzle count once even if generated more than once.
    summary = {"traces": len({(r["id"], r["target"]) for r in selected}),
               "puzzles": len({r["id"] for r in selected}), "rows": len(records),
               "tokens": sum(s["n_tokens"] for s in sources), "budget": budget}
    write_rows(TRAIN / f"{name}.jsonl", records)
    write_rows(TRAIN / f"{name}.sources.jsonl", sources)
    write(TRAIN / f"{name}.json", summary)
    return summary


def dropped(records, sources, tok, max_len):
    for i, (r, src) in enumerate(zip(records, sources, strict=True)):
        n = sum(len(tok.encode(r[k], add_special_tokens=False)) for k in ("prompt", "target")) + 1
        if n > max_len:
            yield {"row": i + 1, "tokens": n, **src}


def prefix(name, records, sources, half):
    if not half:
        return TRAIN / f"{name}.jsonl", records, sources
    path = TRAIN / f"{name}_half.jsonl"
    total = 0
    for i, s in enumerate(sources, 1):
        total += s["n_tokens"]
        if total >= half:
            break
    write_rows(path, records[:i])
    return path, records[:i], sources[:i]
