"""BoxNet: generator, prompt, plan extraction, checker. No LLM is used anywhere in this file."""
import ast, json, random, re

LEVELS = {1: (2, 3, 2), 2: (2, 4, 3), 3: (3, 4, 3), 4: (3, 4, 4), 5: (3, 6, 4), 6: (4, 6, 5)}  # rows, cols, boxes


def cell(r, c): return f"C{r},{c}"
def rc(s): return tuple(int(x) for x in s[1:].split(","))
def key(p): return json.dumps([p["rows"], p["cols"], p["initial"], p["goal"]], sort_keys=True)


def generate(level, n, seed, exclude=frozenset()):
    """n unique puzzles. Starts are distinct, goals are distinct, every box must move."""
    rows, cols, k = LEVELS[level]
    rng, out, seen = random.Random(seed), [], set(exclude)
    cells = [cell(r, c) for r in range(1, rows + 1) for c in range(1, cols + 1)]
    for _ in range(200 * n + 1000):
        if len(out) == n: break
        a, b = rng.sample(cells, k), rng.sample(cells, k)
        if any(x == y for x, y in zip(a, b)): continue
        names = [f"box{i + 1}" for i in range(k)]
        p = {"rows": rows, "cols": cols, "initial": dict(zip(names, a)), "goal": dict(zip(names, b))}
        if key(p) in seen: continue
        seen.add(key(p))
        p["id"] = f"box-L{level}-s{seed}-{len(out):04d}"
        out.append(p)
    if len(out) < n: raise ValueError(f"level {level}: only {len(out)} unique puzzles, asked for {n}")
    return out


def prompt(p):
    ex = json.dumps([p["initial"], "...", p["goal"]]).replace('"..."', "...")
    return f"""Solve this box-moving puzzle.

Grid: {p['rows']} rows x {p['cols']} columns. Cell "Cr,c" is row r, column c.
Two cells are adjacent if they share a side (not diagonally).
Initial state: {json.dumps(p['initial'])}
Goal state: {json.dumps(p['goal'])}

A plan is a JSON list of states. Each state maps every box to its cell.
Rules:
1. The first state is the initial state and the last state is the goal state.
2. From one state to the next, each box stays or moves to one adjacent cell.
3. In one step, at most one box may leave the same cell. Boxes may share a cell.

Every time you have a complete candidate plan, including while you are thinking, write it in full between <<< and >>>.
Finish with your final plan in the same format:
<<<{ex}>>>"""


def check(p, plan):
    """(ok, reason). Same rules as the BoxNet_v2 checker in R1-Code-Interpreter."""
    if not isinstance(plan, list) or len(plan) < 2: return False, "too_short"
    names = set(p["initial"])
    for s in plan:
        if not isinstance(s, dict) or set(s) != names: return False, "wrong_boxes"
    if plan[0] != p["initial"]: return False, "wrong_start"
    if plan[-1] != p["goal"]: return False, "wrong_goal"
    for a, b in zip(plan, plan[1:]):
        left = set()
        for box in names:
            if a[box] == b[box]: continue
            try: (r1, c1), (r2, c2) = rc(a[box]), rc(b[box])
            except Exception: return False, "bad_cell"
            if not (1 <= r2 <= p["rows"] and 1 <= c2 <= p["cols"]): return False, "off_grid"
            if abs(r1 - r2) + abs(c1 - c2) != 1: return False, "not_adjacent"
            if a[box] in left: return False, "two_left_same_cell"
            left.add(a[box])
    return True, "ok"


def _clean(s): return {k: re.sub(r"\s+", "", v) for k, v in s.items()}


def _parse(txt):
    for f in (json.loads, ast.literal_eval):
        try: v = f(txt)
        except Exception: continue
        if isinstance(v, list) and v and all(isinstance(s, dict) and all(isinstance(x, str) for x in s.values()) for s in v):
            return [_clean(s) for s in v]
    return None


def extract(p, text):
    """Every candidate plan in text, in order: [{'start','end','plan','how','ok','reason'}].
    'list'  = a bracketed list of states.
    'steps' = states written one by one; a candidate runs from the initial state to the goal state."""
    out, i = [], 0
    while (i := text.find("[", i)) != -1:
        depth, j = 0, i
        while j < len(text) and j - i < 20000:
            depth += (text[j] == "[") - (text[j] == "]")
            if depth == 0: break
            j += 1
        plan = _parse(text[i:j + 1]) if depth == 0 and j < len(text) else None
        if plan:
            out.append({"start": i, "end": j + 1, "plan": plan, "how": "list"}); i = j + 1
        else: i += 1
    spans = [(c["start"], c["end"]) for c in out]
    names, cur, start = set(p["initial"]), None, 0
    for m in re.finditer(r"\{[^{}]*\}", text):
        if any(a <= m.start() < b for a, b in spans): cur = None; continue
        s = _parse("[" + m.group() + "]")
        if not s or set(s[0]) != names: continue
        s = s[0]
        if s == p["initial"]: cur, start = [s], m.start()
        elif cur is not None:
            cur.append(s)
            if s == p["goal"]: out.append({"start": start, "end": m.end(), "plan": cur, "how": "steps"}); cur = None
    for c in out: c["ok"], c["reason"] = check(p, c["plan"])
    return sorted(out, key=lambda c: c["end"])


def solve(p):
    """A legal plan. Every puzzle is solvable, so this is for tests and demos, not for filtering."""
    s, plan = dict(p["initial"]), [dict(p["initial"])]
    dist = lambda b: sum(abs(x - y) for x, y in zip(rc(s[b]), rc(p["goal"][b])))
    while s != p["goal"]:
        nxt, left = dict(s), set()
        for b in sorted(s, key=lambda b: -dist(b)):
            if dist(b) == 0 or s[b] in left: continue
            (r, c), (gr, gc) = rc(s[b]), rc(p["goal"][b])
            nxt[b] = cell(r + (gr > r) - (gr < r), c) if r != gr else cell(r, c + (gc > c) - (gc < c))
            left.add(s[b])
        s = nxt; plan.append(dict(s))
    return plan
