"""Atomic experiment artifacts. A completed file is the unit of recovery."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path("data")
RUNS = Path("runs")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_text(path, text, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent,
                            delete=False) as f:
        tmp = Path(f.name)
        f.write(text)
    try:
        if exclusive and os.name == "nt":
            tmp.rename(path)  # Windows rename refuses to replace existing files
        elif exclusive:
            os.link(tmp, path)  # POSIX rename would replace the destination
        else:
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def write(path, value, *, exclusive=False):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
               exclusive=exclusive)


def write_rows(path, records, *, exclusive=False):
    write_text(path, "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                             for r in records), exclusive=exclusive)


def key(row):
    return row["id"], row["sample"]


def artifacts(stage, arm, split):
    prefix = RUNS / stage / f"{arm}_{split}"
    return tuple(Path(f"{prefix}.{suffix}") for suffix in
                 ("traces.jsonl", "labels.jsonl", "groups.json", "metrics.json"))
