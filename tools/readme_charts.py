"""Rebuild the README's standalone SVG figures from published aggregates only."""

import json
from html import escape
from math import ceil
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
NAMES = {
    "base": "Base", "base2": "Base (seed 2)", "A": "Adapter A", "B": "Adapter B",
    "R": "Random", "soup": "Soup", "router": "Router", "D": "Distill",
    "sequential": "Sequential",
}

# Keep labels, ticks and marks legible when GitHub embeds the SVG as an image.
COLORS = {
    "paper": ("#fbfcfe", "#111820"), "ink": ("#15283e", "#edf4fc"),
    "muted": ("#475e75", "#b5c5d7"), "grid": ("#dce4ec", "#304052"),
    "axis": ("#8194a9", "#8da3be"), "band": ("#e5f5f1", "#153431"),
    "teal": ("#007e72", "#4ad6be"), "blue": ("#4265bc", "#87a8ff"),
    "rust": ("#c45b32", "#ffa479"), "slate": ("#627791", "#9eb1c9"),
}


class Chart:
    def __init__(self, height, title, description):
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="920" height="{height}" '
            f'viewBox="0 0 920 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            '<style>',
            'text {font-family: "Segoe UI", Helvetica, Arial, sans-serif; font-variant-numeric: tabular-nums}',
            'text, rect, circle {fill: currentColor} line {stroke: currentColor}',
            'text {paint-order: stroke; stroke-width: 4px; stroke-linejoin: round}',
            f'text {{stroke: {COLORS["paper"][0]}}}',
            *[f'.{name} {{color: {light}}}' for name, (light, _) in COLORS.items()],
            '@media (prefers-color-scheme: dark) {',
            f'text {{stroke: {COLORS["paper"][1]}}}',
            *[f'.{name} {{color: {dark}}}' for name, (_, dark) in COLORS.items()],
            '}', '</style>',
        ]
        self.rect(0, 0, 920, height, "paper", 12)

    def text(self, x, y, label, size=19, color="ink", anchor="start", weight=400):
        self.parts.append(
            f'<text class="{color}" x="{x:.2f}" y="{y + size * .34:.2f}" '
            f'text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">'
            f'{escape(str(label))}</text>')

    def rect(self, x, y, w, h, color, radius=3):
        self.parts.append(
            f'<rect class="{color}" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" '
            f'height="{h:.2f}" rx="{radius}"/>')

    def line(self, x1, y1, x2, y2, color="grid", width=1):
        self.parts.append(
            f'<line class="{color}" x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" '
            f'y2="{y2:.2f}" stroke-width="{width}"/>')

    def dot(self, x, y, color):
        self.parts.append(f'<circle class="{color}" cx="{x:.2f}" cy="{y:.2f}" r="7"/>')

    def tick(self, x, label, zero=False):
        self.text(x, 65, label, 16, "muted", "middle")
        self.line(x, 83, x, self.height - 16, "axis" if zero else "grid", 2 if zero else 1)

    def interval(self, left, right, y, color):
        self.line(left, y, right, y, color, 3)
        for x in (left, right):
            self.line(x, y - 6, x, y + 6, color, 2)

    def svg(self):
        return "\n".join([*self.parts, "</svg>", ""])


def leaderboard(arms, order):
    chart = Chart(139 + 39 * (len(order) - 1),
                  "BoxNet accuracy and tokens per correct answer",
                  "Models ordered by held-out accuracy. Token cost includes failed attempts.")
    for x, title in [(24, "Model"), (182, "BoxNet accuracy ↑"), (570, "Tokens per correct answer ↓")]:
        chart.text(x, 31, title, 22, weight=700)
    ceiling = 2000 * ceil(max(m["tokens_per_correct"] for m in arms.values()) / 2000)
    chart.rect(10, 85, 900, 36, "band", 6)
    for i in range(5):
        chart.tick(182 + 265 * i / 4, f"{25 * i}%")
        chart.tick(570 + 252 * i / 4, f"{ceiling * i / 4:,.0f}")
    for i, key in enumerate(order):
        m, y = arms[key], 103 + 39 * i
        weight = 700 if i == 0 or key == "base" else 500
        chart.text(24, y, NAMES[key], weight=weight)
        chart.rect(182, y - 8, 265 * m["acc"], 16, "teal")
        chart.text(532, y, f'{m["acc"]:.2%}', anchor="end", weight=weight)
        chart.rect(570, y - 8, 252 * m["tokens_per_correct"] / ceiling, 16, "blue")
        chart.text(894, y, f'{m["tokens_per_correct"]:,.0f}', anchor="end", weight=weight)
    return chart.svg()


def failures(results):
    chart = Chart(357, "What went wrong on Base and Adapter A?",
                  "Counts of unsuccessful draws by failure mode, with the same sample size for each model.")
    categories = [("lost_truncated", "Lost to truncation"),
                  ("lost_overwritten", "Overwritten"), ("not_found", "No correct plan found")]
    counts = {k: results["test_failures"][k]["draw_counts"] for k in ("base", "A")}
    step = 10 * ceil(max(c[key] for c in counts.values() for key, _ in categories) / 40)
    chart.text(24, 31, f'Failed draws out of {results["arms"]["base"]["traces"]}', 22, weight=700)
    for i in range(5):
        y = 298 - i * 55
        chart.text(63, y, i * step, 16, "muted", "end")
        chart.line(80, y, 894, y, "grid" if i else "axis")
    for i, (category, title) in enumerate(categories):
        x = 215 + 271 * i
        chart.text(x, 329, title, anchor="middle", weight=600)
        for dx, key, color in [(-37, "base", "slate"), (37, "A", "teal")]:
            count = counts[key][category]
            height = 55 * count / step
            chart.rect(x + dx - 33, 298 - height, 66, height, color)
            chart.text(x + dx, 282 - height, count, 19, anchor="middle", weight=700)
    for x, name, color in [(650, "Base", "slate"), (758, "Adapter A", "teal")]:
        chart.rect(x, 23, 16, 16, color)
        chart.text(x + 25, 31, name)
    return chart.svg()


def puzzles(arms, order):
    rows = [key for key in order if key != "base"]
    chart = Chart(139 + 39 * (len(rows) - 1), "Puzzle outcomes compared with Base",
                  "Left bars count newly broken puzzles. Right bars count newly solved puzzles.")
    chart.text(24, 31, "Model", 22, weight=700)
    chart.text(319, 31, "Newly broken", 20, anchor="end", weight=700)
    chart.text(350, 31, "Newly solved", 20, weight=700)
    chart.text(894, 31, "Net", 20, anchor="end", weight=700)
    # Counts on both sides of zero must use the same pixels per puzzle.
    step = max(1, ceil(max(m["newly_broken"] for m in arms.values()) / 2),
               ceil(max(m["newly_solved"] for m in arms.values()) / 7))
    zero, unit = 334, 68 / step
    for i in range(-2 * step, 7 * step + 1, step):
        chart.tick(zero + i * unit, abs(i), zero=i == 0)
    for i, key in enumerate(rows):
        lost, won = arms[key]["newly_broken"], arms[key]["newly_solved"]
        y = 103 + 39 * i
        chart.text(24, y, NAMES[key], weight=500)
        chart.rect(zero - lost * unit, y - 8, lost * unit, 16, "rust", 0)
        chart.rect(zero, y - 8, won * unit, 16, "teal", 0)
        chart.text(zero - lost * unit - 9, y, lost, 18, anchor="end", weight=600)
        chart.text(zero + won * unit + 9, y, won, 18, weight=600)
        chart.text(894, y, f"{won - lost:+d}".replace("-", "−"), anchor="end", weight=700)
    return chart.svg()


def comparisons(results):
    exploratory = results["exploratory"]
    rows = [
        ("A vs Base", results["arms"]["A"]), ("B vs Base", results["arms"]["B"]),
        ("Soup vs Random", results["H3"]), ("Router vs Soup", exploratory["router_vs_soup"]),
        ("Soup vs A", exploratory["soup_vs_A"]), ("Distill vs A", exploratory["D_vs_A"]),
        ("Sequential vs A", exploratory["sequential_vs_A"]),
    ]
    chart = Chart(393, "Paired differences in BoxNet accuracy",
                  "Each dot is the first model minus the second. Whiskers show 95% paired bootstrap intervals.")
    chart.text(24, 31, "Comparison", 21, weight=700)
    chart.text(212, 31, "Accuracy difference (pp)", 21, weight=700)
    chart.text(705, 31, "Change", 19, anchor="end", weight=700)
    chart.text(894, 31, "95% interval", 19, anchor="end", weight=700)
    step = max(1, ceil(max(-m["acc_ci"][0] for _, m in rows) * 100),
               ceil(max(m["acc_ci"][1] for _, m in rows) * 100 / 3.5))
    scale = 9000 / step
    for i in range(-1, 4):
        chart.tick(302 + 90 * i, str(i * step).replace("-", "−"), zero=i == 0)

    def pp(value):
        return f"{value * 100:+.2f}".replace("-", "−")

    for i, (name, data) in enumerate(rows):
        lo, hi = data["acc_ci"]
        delta, y = data["acc_diff"], 105 + 42 * i
        chart.text(24, y, name, weight=500)
        chart.interval(302 + scale * lo, 302 + scale * hi, y, "blue")
        chart.dot(302 + scale * delta, y, "blue")
        chart.text(705, y, pp(delta), 19, anchor="end", weight=700)
        chart.text(894, y, f"{pp(lo)} to {pp(hi)}", 17, "muted", "end")
    return chart.svg()


def selection(rules):
    chart = Chart(412, "Selection quality on GSM8K",
                  "Lower error share and higher recall are better. Whiskers cover variation in error placement.")
    chart.text(24, 31, "Recall of hard, clean examples", 22, weight=700)
    chart.text(894, 31, "95% placement intervals", 18, "muted", "end")
    step = max(1, ceil(max(r["planted_share"][2] for r in rules.values()) * 100 / 5))
    for i in range(6):
        x, y = 90 + 158 * i, 336 - 54 * i
        chart.line(x, 66, x, 336)
        chart.line(90, y, 880, y)
        chart.text(x, 358, f"{i * step}%", 16, "muted", "middle")
        chart.text(74, y, f"{i * 20}%", 16, "muted", "end")
    chart.text(485, 390, "Planted errors among selected examples", 20, anchor="middle", weight=600)
    # Keep the four direct labels clear of both sets of whiskers.
    labels = [("trace", "Trace", 54, -14), ("random", "Random", -18, -40),
              ("high_loss", "High loss", 35, -23), ("wrong_now", "Wrong current answer", -88, -8)]
    for key, name, dx, dy in labels:
        x, left, right = [90 + 158 * p * 100 / step for p in rules[key]["planted_share"]]
        y, bottom, top = [336 - 270 * p for p in rules[key]["hard_recall"]]
        color = "teal" if key == "trace" else "blue"
        chart.interval(left, right, y, color)
        chart.line(x, top, x, bottom, color, 3)
        for end in (top, bottom):
            chart.line(x - 6, end, x + 6, end, color, 2)
        chart.dot(x, y, color)
        chart.text(x + dx, y + dy, name, 20, anchor="start" if dx > 0 else "end", weight=600)
    return chart.svg()


def figures(results):
    arms = results["arms"]
    order = sorted(arms, key=lambda k: -arms[k]["acc"])
    return {
        "accuracy-and-cost.svg": leaderboard(arms, order),
        "failure-modes.svg": failures(results),
        "puzzle-changes.svg": puzzles(arms, order),
        "accuracy-differences.svg": comparisons(results),
        "label-selection.svg": selection(results["H1"]["rules"]),
    }


if __name__ == "__main__":
    target = REPORTS / "figures"
    target.mkdir(exist_ok=True)
    for filename, svg in figures(json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))).items():
        (target / filename).write_text(svg, encoding="utf-8", newline="\n")
