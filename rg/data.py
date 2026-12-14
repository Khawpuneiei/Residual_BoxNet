"""Deterministic, write-once splits. Test data are materialized only at S9."""
import random

from . import boxnet, gsm8k
from .io import DATA, rows, write_rows


def save_split(path, items):
    write_rows(path, items, exclusive=True)


def assert_disjoint(splits):
    seen, ids = set(), set()
    for split in splits:
        for p in split:
            k = boxnet.key(p)
            if k in seen or p["id"] in ids:
                raise ValueError(f"duplicate puzzle key or id: {p['id']}")
            seen.add(k)
            ids.add(p["id"])
    return seen


def box_split(name, level, spec):
    path = DATA / f"box_{name}.jsonl"
    # Always validate existing artifacts, including an interrupted stage's inputs.
    others = [rows(p) for p in sorted(DATA.glob("box_*.jsonl")) if p != path]
    exclude = assert_disjoint(others)
    if path.exists():
        items = rows(path)
        if len(items) != spec["n"] or any(
            p["id"] != f"box-L{level}-s{spec['seed']}-{i:04d}" for i, p in enumerate(items)
        ):
            raise ValueError(f"split disagrees with config: {path}")
    else:
        items = boxnet.generate(level, exclude=exclude, **spec)
        save_split(path, items)
    assert_disjoint([*others, items])
    return items


def gsm_split(name, spec):
    path = DATA / f"gsm_{name}.jsonl"
    if not path.exists():
        from datasets import load_dataset

        source = load_dataset("openai/gsm8k", "main", split=spec["split"])
        indices = random.Random(spec["seed"]).sample(range(len(source)), spec["n"])
        items = []
        for i in indices:
            r = source[i]
            items.append({"id": f"gsm-{spec['split']}-{i}", "question": r["question"],
                          "gold": gsm8k.gold(r), "solution": gsm8k.solution(r)})
        save_split(path, items)
    result = rows(path)
    if len(result) != spec["n"] or len({p["id"] for p in result}) != spec["n"]:
        raise ValueError(f"invalid GSM8K split: {name}")
    return result


def prepare(cfg):
    for level in (2, 1):
        box_split(f"smoke{level}", level, {"n": 5, "seed": 99})
    for level in boxnet.LEVELS:
        box_split(f"calib{level}", level, cfg["splits"]["calib"])
    gsm_split("planted", cfg["gsm8k"]["planted"])
