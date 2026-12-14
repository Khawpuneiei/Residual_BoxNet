"""GSM8K: prompt, answer extraction, planted wrong answers."""
import re

NUM = r"-?\$?\d[\d,]*(?:\.\d+)?"
CUE = re.compile(r"\\boxed\{([^{}]*)\}|(?:final answer|answer)\s*(?:is|=|:)\s*\**\s*(" + NUM + ")", re.I)


def norm(x):
    m = re.search(NUM, x or "")
    if not m: return None
    return float(m.group().replace(",", "").replace("$", ""))


def gold(row): return norm(row["answer"].rsplit("####", 1)[1])
def solution(row): return re.sub(r"<<.*?>>", "", row["answer"]).strip()


def prompt(q):
    return (f"{q.strip()}\n\nEvery time you reach a candidate answer, including while you are thinking, "
            "write it as \\boxed{number}. Finish with your final answer as \\boxed{number}.")


def extract(text):
    """Only explicit answers count: \\boxed{..} or 'answer is ..'. Loose numbers are ignored on purpose."""
    out = []
    for m in CUE.finditer(text):
        v = norm(m.group(1) or m.group(2))
        if v is not None: out.append({"start": m.start(), "end": m.end(), "value": v})
    return out


def wrong_answer(g, rng):
    """A nearby wrong integer, used to plant a broken label."""
    span = max(3, int(abs(g) * 0.3))
    while True:
        w = g + rng.randint(-span, span)
        if w != g and (w >= 0 or g < 0): return float(w)
