#!/usr/bin/env python3
"""Grounded Multi-Family Visual Reasoning Curriculum (2 Dec 2026).

Generates 100% programmatically verified visual reasoning items across 4 zero-supervision families
(multi_chart, geom_visual, diagram_flow, visual_grid) plus optional integration of disclosed-tool
COCO photo items (photo_grounded from hard_bank_20261121). Zero benchmark images or answers.

Each task is addressable by a compact Proposer grammar specification:
    family | subtype | difficulty | answer_format

Subcommands:
    build_screen OUT [--per_spec 12] [--seed 2026120210]   Build screening bank across all specs
    build_bank   OUT [--n_train 4000] [--n_probe 400]      Build train + pixel-disjoint probe banks
    self_check                                             Verify every spec renders cleanly
"""
import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

LETTER_INST = "Answer with the option's letter from the given choices directly."
NUMBER_INST = "Answer the question with a single integer number."
PHRASE_INST = "Answer the question using a single word or phrase."

# Structured grammar specs: (family, subtype, difficulties, allowed_formats)
SPECS = [
    # 1. Multi-series, single-series & axis-reading charts
    ("multi_chart", "chart_arith", ("easy", "medium", "hard"), ("number", "letter")),
    ("multi_chart", "chart_second", ("medium", "hard"), ("letter", "text")),
    ("multi_chart", "chart_compare", ("medium", "hard"), ("yesno",)),
    ("multi_chart", "series_gap_max", ("easy", "medium", "hard"), ("letter", "text")),
    ("multi_chart", "series_total_diff", ("easy", "medium", "hard"), ("number", "letter")),
    ("multi_chart", "series_compare_avg", ("medium", "hard"), ("yesno",)),
    ("multi_chart", "axis_arith", ("medium", "hard"), ("number", "letter")),
    # 2. 2D Visual geometry & math
    ("geom_visual", "composite_area", ("easy", "medium", "hard"), ("number", "letter")),
    ("geom_visual", "triangle_angles", ("easy", "medium", "hard"), ("number", "letter")),
    ("geom_visual", "coord_triangle", ("medium", "hard"), ("number", "letter")),
    # 3. Directed labeled process/causal diagrams
    ("diagram_flow", "hop_reach", ("easy", "medium", "hard"), ("letter",)),
    ("diagram_flow", "path_count", ("medium", "hard"), ("number", "letter")),
    ("diagram_flow", "causal_verify", ("medium", "hard"), ("yesno",)),
    # 4. Spatial colored shape grids
    ("visual_grid", "spatial_conj_count", ("easy", "medium", "hard"), ("number", "letter")),
    ("visual_grid", "grid_nav", ("medium", "hard"), ("letter",)),
    ("visual_grid", "grid_compare", ("medium", "hard"), ("yesno",)),
    # 5. Anti-hallucination & visual-illusion verification (100% programmatic, 50/50 counterfactual yes/no)
    ("visual_verify", "illusion_length", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "illusion_circle", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "illusion_parallel", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "chart_conflict", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "spot_diff_panels", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "stroop_count_verify", ("medium", "hard"), ("yesno", "number")),
]

FALLBACK_WORDS = [
    "alpha", "bravo", "cedar", "delta", "ember", "frost", "grove", "haven",
    "ivory", "joker", "knoll", "lemon", "maple", "nexus", "olive", "pearl",
    "quartz", "river", "solar", "tiger", "ultra", "vivid", "whale", "xenon",
    "yield", "zebra", "amber", "basil", "coral", "drift", "eagle", "flame",
    "grain", "heron", "inlet", "jewel", "kelp", "lotus", "mango", "north",
    "orbit", "plume", "quill", "ridge", "stone", "tulip", "umber", "vapor",
]

_PROJ_ROOT = Path(os.environ.get("GLC_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
VOCAB_PATH = Path(os.environ.get("GLC_VOCAB_PATH", _PROJ_ROOT / "data/tokenizer.json"))
HARD_BANK_PATH = Path(os.environ.get("GLC_HARD_BANK_PATH", _PROJ_ROOT / "runs/hard_bank_20261121/items_all.json"))


def load_words():
    if VOCAB_PATH.is_file():
        vocab = json.loads(VOCAB_PATH.read_text())["model"]["vocab"]
        ws = sorted({t[1:] for t in vocab if t.startswith("Ġ") and re.fullmatch(r"[a-z]{4,7}", t[1:])})
        if len(ws) >= 500:
            return ws
    return list(FALLBACK_WORDS)


def _mc(rng, q, answer, distractors):
    uniq = []
    for d in distractors:
        s = str(d)
        if s != str(answer) and s not in uniq:
            uniq.append(s)
    assert len(uniq) >= 3, f"Need >=3 distractors for {answer!r}, got {uniq}"
    opts = rng.sample(uniq, 3) + [str(answer)]
    rng.shuffle(opts)
    letter = "ABCD"[opts.index(str(answer))]
    dot = rng.random() < 0.5
    lines = [f"{L}. {o}" if dot else f"({L}) {o}" for L, o in zip("ABCD", opts)]
    return q + "\n" + "\n".join(lines) + "\n" + LETTER_INST, letter


def _int_distractors(rng, ans, lo=0):
    deltas = [-12, -9, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 9, 12]
    pool = [ans + d for d in deltas if ans + d >= lo and ans + d != ans]
    if len(pool) < 6:
        pool = [v for v in range(lo, max(lo + 20, ans + 15)) if v != ans]
    return [str(v) for v in rng.sample(pool, min(8, len(pool)))]


def _fig_to_rgb(fig):
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# Family 1: multi_chart
# ---------------------------------------------------------------------------
def gen_multi_chart(rng, ws, subtype, difficulty, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    if subtype == "chart_arith":
        n = {"easy": 4, "medium": 6, "hard": 8}[difficulty]
        cats = rng.sample(ws, n)
        kind = rng.choice(("diff", "sum", "mean"))
        vals = [rng.randint(5, 95) for _ in range(n)]
        if kind == "mean":
            vals[-1] += (-sum(vals)) % n
            q, ans = "What is the average of all the values in the chart?", sum(vals) // n
        else:
            a, b = rng.sample(range(n), 2)
            q = (f'What is the difference between the values of "{cats[a]}" and "{cats[b]}"?' if kind == "diff"
                 else f'What is the sum of the values of "{cats[a]}" and "{cats[b]}"?')
            ans = abs(vals[a] - vals[b]) if kind == "diff" else vals[a] + vals[b]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.bar(cats, vals, color=plt.cm.tab10(rng.randint(0, 9)), edgecolor="black", linewidth=0.5)
        for k, v in enumerate(vals):
            ax.text(k, v + 1.0, str(v), ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(vals) + 14)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
        im = _fig_to_rgb(fig)
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans, _int_distractors(rng, ans, lo=0))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
        return im, q_out, ans_out, dict(cats=cats, vals=vals, kind=kind)

    if subtype in ("chart_second", "chart_compare"):
        n = 6 if difficulty == "medium" else rng.randint(8, 11)
        cats = rng.sample(ws, n)
        gap = rng.uniform(0.06, 0.16) if difficulty == "medium" else rng.uniform(0.02, 0.08)
        shown = rng.random() < 0.5
        horizontal = rng.random() < 0.3
        vals = [rng.uniform(12, 95) for _ in range(n)]
        if subtype == "chart_compare":
            a, b = rng.sample(range(n), 2)
            taller = rng.random() < 0.5
            vals[b] = vals[a] / (1 + gap) if taller else vals[a] * (1 + gap)
            vals = [min(v, 115) for v in vals]
            q = f'Is the bar for "{cats[a]}" taller than the bar for "{cats[b]}"?'
            ans_raw = "yes" if vals[a] > vals[b] else "no"
        else:
            top = max(vals)
            second = top / (1 + gap)
            third = second / (1 + gap)
            order = rng.sample(range(n), n)
            vals[order[0]], vals[order[1]] = top, second
            for i in order[2:]:
                vals[i] = min(vals[i], third * rng.uniform(0.3, 1.0))
            q = "Which label has the second-highest value?"
            ans_raw = cats[order[1]]
        fig, ax = plt.subplots(figsize=(6.4, 4.3))
        colors = None if rng.random() < 0.5 else [plt.cm.tab10(rng.randint(0, 9))] * n
        (ax.barh if horizontal else ax.bar)(cats, vals, color=colors)
        if shown:
            for i, v in enumerate(vals):
                if horizontal:
                    ax.text(v, i, f" {v:.1f}", va="center", fontsize=7.5)
                else:
                    ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        if not horizontal:
            plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8.5)
        im = _fig_to_rgb(fig)
        if subtype == "chart_compare":
            q_out, ans_out = q + "\n" + PHRASE_INST, ans_raw
        elif fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans_raw, [c for c in cats if c != ans_raw])
        else:
            q_out, ans_out = q + "\n" + PHRASE_INST, ans_raw
        return im, q_out, ans_out, dict(cats=cats, shown=shown, horizontal=horizontal)

    if subtype == "axis_arith":
        n = 5 if difficulty == "medium" else rng.randint(6, 8)
        step = 10 if difficulty == "medium" else 5
        cats = rng.sample(ws, n)
        vals = [rng.randint(2, 16) * step for _ in range(n)]
        a, b = rng.sample(range(n), 2)
        op = rng.choice(("sum", "diff"))
        ans = vals[a] + vals[b] if op == "sum" else abs(vals[a] - vals[b])
        q = (f'Using the y-axis, what is the sum of the values for "{cats[a]}" and "{cats[b]}"?'
             if op == "sum" else
             f'Using the y-axis, what is the absolute difference between the values for "{cats[a]}" and "{cats[b]}"?')
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.bar(cats, vals, color=plt.cm.tab10(rng.randint(0, 7)), edgecolor="black", linewidth=0.7)
        ymax = int(math.ceil((max(vals) + step) / (2 * step)) * (2 * step))
        ax.set_ylim(0, ymax)
        ax.set_yticks(list(range(0, ymax + 1, step)))
        ax.yaxis.grid(True, linestyle="--", alpha=0.65, color="#555555")
        ax.set_axisbelow(True)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Value", fontsize=9)
        im = _fig_to_rgb(fig)
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans, [str(max(0, ans + d * step)) for d in (-3, -2, -1, 1, 2, 3) if ans + d * step >= 0])
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
        return im, q_out, ans_out, dict(cats=cats, vals=vals, op=op)

    n = {"easy": 4, "medium": 5, "hard": 7}[difficulty]
    if subtype == "series_total_diff":
        n = {"easy": 3, "medium": 4, "hard": 5}[difficulty]
    cats = rng.sample(ws, n)
    s1_name, s2_name = rng.sample(["Alpha", "Beta", "Gamma", "North", "South", "East", "West"], 2)
    v1 = [rng.randint(12, 88) for _ in range(n)]
    v2 = [rng.randint(12, 88) for _ in range(n)]

    if subtype == "series_gap_max":
        # Guarantee a unique maximum gap by >= 4 units
        target = rng.randrange(n)
        for i in range(n):
            if i == target:
                base = rng.randint(20, 55)
                gap = rng.randint(28, 42)
                if rng.random() < 0.5:
                    v1[i], v2[i] = base + gap, base
                else:
                    v1[i], v2[i] = base, base + gap
            else:
                base = rng.randint(20, 70)
                gap = rng.randint(2, 22)
                if rng.random() < 0.5:
                    v1[i], v2[i] = base + gap, base
                else:
                    v1[i], v2[i] = base, base + gap
        ans_cat = cats[target]
        q = f"In which category is the absolute difference between {s1_name} and {s2_name} the largest?"
        shown = difficulty != "hard"
    elif subtype == "series_total_diff":
        ans_val = abs(sum(v1) - sum(v2))
        q = f"What is the absolute difference between the total of {s1_name} and the total of {s2_name} across all categories?"
        shown = True
    elif subtype == "series_compare_avg":
        want_yes = rng.random() < 0.5
        margin = rng.randint(2, 9) if difficulty == "hard" else rng.randint(8, 20)
        diff = sum(v1) - sum(v2)
        if want_yes and diff <= 0:
            v1[0] += (-diff) + margin
        elif (not want_yes) and diff >= 0:
            v2[0] += diff + margin
        assert (sum(v1) > sum(v2)) == want_yes
        ans_yn = "yes" if want_yes else "no"
        q = f"Is the average value of {s1_name} strictly greater than the average value of {s2_name}?"
        shown = True
    else:
        raise ValueError(subtype)

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x = np.arange(n)
    w = 0.36
    c1, c2 = rng.sample(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"], 2)
    b1 = ax.bar(x - w / 2, v1, w, label=s1_name, color=c1, edgecolor="black", linewidth=0.5)
    b2 = ax.bar(x + w / 2, v2, w, label=s2_name, color=c2, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0, max(max(v1), max(v2)) + 16)
    ax.yaxis.grid(True, linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, fontsize=9)
    if shown:
        for bars in (b1, b2):
            for rect in bars:
                h = int(rect.get_height())
                ax.text(rect.get_x() + rect.get_width() / 2, h + 1.2, str(h), ha="center", va="bottom", fontsize=7.5)
    im = _fig_to_rgb(fig)

    if subtype == "series_gap_max":
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans_cat, [c for c in cats if c != ans_cat])
        else:
            q_out, ans_out = q + "\n" + PHRASE_INST, ans_cat
    elif subtype == "series_total_diff":
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans_val, _int_distractors(rng, ans_val, lo=0))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans_val)
    else:
        q_out, ans_out = q + "\n" + PHRASE_INST, ans_yn
    return im, q_out, ans_out, dict(cats=cats, v1=v1, v2=v2)


# ---------------------------------------------------------------------------
# Family 2: geom_visual
# ---------------------------------------------------------------------------
def gen_geom_visual(rng, ws, subtype, difficulty, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    if subtype == "composite_area":
        # L-shape formed by outer W x H rectangle minus top-right (W - w1) x (H - h1) cutout
        W = rng.randint(8, 16) if difficulty != "hard" else rng.randint(12, 24)
        H = rng.randint(8, 16) if difficulty != "hard" else rng.randint(12, 24)
        w1 = rng.randint(3, W - 3)
        h1 = rng.randint(3, H - 3)
        w2, h2 = W - w1, H - h1
        ask_perim = (difficulty == "easy" and rng.random() < 0.35) or (difficulty == "medium" and rng.random() < 0.3)
        if ask_perim:
            ans = 2 * (W + H)
            q = "What is the perimeter of the shaded L-shaped figure?"
        else:
            ans = W * H - w2 * h2
            q = "What is the total area of the shaded L-shaped figure?"
        pts = [(0, 0), (W, 0), (W, h1), (w1, h1), (w1, H), (0, H)]
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        poly = Polygon(pts, closed=True, facecolor="#a6cee3", edgecolor="#1f78b4", linewidth=2.2)
        ax.add_patch(poly)
        # Label 4 non-redundant edges (and optionally 2 redundant in easy)
        ax.text(W / 2, -0.7, str(W), ha="center", va="top", fontsize=11, fontweight="bold")
        ax.text(-0.6, H / 2, str(H), ha="right", va="center", fontsize=11, fontweight="bold")
        ax.text(w1 / 2, H + 0.5, str(w1), ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.text(W + 0.5, h1 / 2, str(h1), ha="left", va="center", fontsize=11, fontweight="bold")
        if difficulty == "easy":
            ax.text(w1 + w2 / 2, h1 + 0.45, str(w2), ha="center", va="bottom", fontsize=10, color="#444444")
            ax.text(w1 + 0.45, h1 + h2 / 2, str(h2), ha="left", va="center", fontsize=10, color="#444444")
        ax.set_xlim(-2.2, W + 2.2)
        ax.set_ylim(-2.0, H + 2.0)
        ax.set_aspect("equal")
        ax.axis("off")
        im = _fig_to_rgb(fig)
        if fmt == "letter":
            wrong = [W * H, w1 * H + w2 * h2, W * h1 + w1 * h1, ans + w2, abs(ans - h2), ans + 4, max(1, ans - 4)]
            q_out, ans_out = _mc(rng, q, ans, wrong + _int_distractors(rng, ans, lo=1))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
        return im, q_out, ans_out, dict(W=W, H=H, w1=w1, h1=h1, ask_perim=ask_perim)

    if subtype == "triangle_angles":
        a = rng.randint(25, 80)
        b = rng.randint(25, min(85, 150 - a))
        c = 180 - a - b
        exterior = difficulty == "hard"
        ans = (180 - c) if exterior else c
        q = ("What is the measure of the exterior angle x in degrees?"
             if exterior else "What is the measure of angle x in degrees?")
        # Construct actual triangle with exact angles a (at A=(0,0)), b (at B=(10,0))
        rad_a, rad_b = math.radians(a), math.radians(b)
        cx = 10.0 * math.tan(rad_b) / (math.tan(rad_a) + math.tan(rad_b))
        cy = cx * math.tan(rad_a)
        fig, ax = plt.subplots(figsize=(5.8, 4.4))
        xs = [0.0, 10.0, cx, 0.0]
        ys = [0.0, 0.0, cy, 0.0]
        ax.fill(xs[:3], ys[:3], facecolor="#fde0dd", edgecolor="#c51b8a", linewidth=2.2)
        if exterior:
            # Extend side AC past C
            dx, dy = cx - 0.0, cy - 0.0
            scale = 3.2 / math.hypot(dx, dy)
            ax.plot([cx, cx + dx * scale], [cy, cy + dy * scale], color="#c51b8a", linewidth=2.2, linestyle="--")
            ax.text(cx + dx * scale * 0.45 + 0.55, cy + dy * scale * 0.25, "x°", fontsize=12, fontweight="bold", color="#b2182b")
        else:
            # Place x° cleanly inside vertex C along the interior angle bisector
            u1x, u1y = (0.0 - cx), (0.0 - cy)
            n1 = math.hypot(u1x, u1y)
            u2x, u2y = (10.0 - cx), (0.0 - cy)
            n2 = math.hypot(u2x, u2y)
            bx, by = u1x / n1 + u2x / n2, u1y / n1 + u2y / n2
            bn = math.hypot(bx, by) or 1.0
            inset = min(1.5, 0.30 * cy)
            ax.text(cx + bx / bn * inset, cy + by / bn * inset, "x°", ha="center", va="center",
                    fontsize=11.5, fontweight="bold", color="#b2182b")
        ax.text(1.3, 0.38, f"{a}°", fontsize=11, fontweight="bold")
        ax.text(8.7, 0.38, f"{b}°", ha="right", fontsize=11, fontweight="bold")
        ax.set_xlim(-1.2, max(11.5, cx + 3.5))
        ax.set_ylim(-1.0, cy + 3.5)
        ax.set_aspect("equal")
        ax.axis("off")
        im = _fig_to_rgb(fig)
        if fmt == "letter":
            wrong = [180 - ans, abs(a - b), a + b, c, ans + 10, max(5, ans - 10), ans + 5, max(5, ans - 5)]
            q_out, ans_out = _mc(rng, q, ans, wrong)
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
        return im, q_out, ans_out, dict(a=a, b=b, c=c, exterior=exterior)

    if subtype == "coord_triangle":
        # 8x8 coordinate grid with horizontal base AB (even product base*height -> exact integer area)
        y0 = rng.randint(1, 5)
        x1 = rng.randint(1, 3)
        base = rng.choice((2, 4, 6)) if difficulty == "medium" else rng.randint(2, 6)
        x2 = min(8, x1 + base)
        base = x2 - x1
        valid_h = [h for h in range(2, 7) if (base * h) % 2 == 0 and (y0 + h <= 8 or y0 - h >= 0)]
        h = rng.choice(valid_h)
        y3 = y0 + h if y0 + h <= 8 else y0 - h
        x3 = rng.randint(0, 8)
        ans = (base * abs(y3 - y0)) // 2
        q = "What is the area of triangle ABC shown on the coordinate grid?"
        fig, ax = plt.subplots(figsize=(5.4, 5.2))
        ax.set_xlim(0, 8); ax.set_ylim(0, 8)
        ax.set_xticks(range(9)); ax.set_yticks(range(9))
        ax.grid(True, linestyle="-", color="#cccccc", linewidth=0.8)
        poly = Polygon([(x1, y0), (x2, y0), (x3, y3)], closed=True, facecolor="#ccebc5", edgecolor="#238b45", linewidth=2.0, alpha=0.85)
        ax.add_patch(poly)
        for name, (px, py) in (("A", (x1, y0)), ("B", (x2, y0)), ("C", (x3, y3))):
            ax.scatter([px], [py], color="#d95f02", s=55, zorder=5)
            ox = -0.35 if px >= 7 else 0.25
            oy = -0.45 if py >= 7 else 0.25
            ax.text(px + ox, py + oy, name, fontsize=11, fontweight="bold", color="#222222")
        ax.set_aspect("equal")
        im = _fig_to_rgb(fig)
        if fmt == "letter":
            wrong = [base * abs(y3 - y0), ans + base, max(1, ans - 2), ans + 2, ans + 3, max(1, ans - 1)]
            q_out, ans_out = _mc(rng, q, ans, wrong + _int_distractors(rng, ans, lo=1))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
        return im, q_out, ans_out, dict(A=(x1, y0), B=(x2, y0), C=(x3, y3), area=ans)

    raise ValueError(subtype)


# ---------------------------------------------------------------------------
# Family 3: diagram_flow
# ---------------------------------------------------------------------------
def gen_diagram_flow(rng, ws, subtype, difficulty, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    layers = {"easy": [1, 2, 2], "medium": [1, 3, 3], "hard": [1, 3, 3, 2]}[difficulty]
    total = sum(layers)
    names = [w.capitalize() for w in rng.sample(ws, total)]

    # Assign (layer, idx) -> node id and coordinates
    coords = {}
    layer_nodes = []
    idx = 0
    for li, cnt in enumerate(layers):
        cur = []
        x = li * 3.0
        ys = [0.0] if cnt == 1 else [(-1.35 * (cnt - 1) / 2.0) + 1.35 * k for k in range(cnt)]
        for y in ys:
            coords[idx] = (x, y)
            cur.append(idx)
            idx += 1
        layer_nodes.append(cur)

    edges = set()
    if subtype == "hop_reach":
        # Guarantee a unique node reachable in exactly k_hops from a chosen source
        k_hops = 2 if difficulty != "hard" else 3
        src = layer_nodes[0][0]
        # Build one exact chain of length k_hops and keep all other branches shorter or non-connecting
        path = [src]
        for li in range(1, k_hops + 1):
            path.append(rng.choice(layer_nodes[li]))
        for a, b in zip(path, path[1:]):
            edges.add((a, b))
        target = path[-1]
        # Add distractor edges that do NOT create another k_hops path from src
        for li in range(len(layer_nodes) - 1):
            for u in layer_nodes[li]:
                for v in layer_nodes[li + 1]:
                    if (u, v) in edges or rng.random() > 0.45:
                        continue
                    # Tentatively add and check exact k_hops reachability from src
                    cand = edges | {(u, v)}
                    cur = {src}
                    for _ in range(k_hops):
                        cur = {b for a, b in cand if a in cur}
                    if cur == {target}:
                        edges = cand
        q = f'Following the arrows from "{names[src]}", which node is reached in exactly {k_hops} steps?'
        ans_name = names[target]
        distractors = [names[i] for i in range(total) if i not in (src, target)]
    elif subtype == "path_count":
        # Add edges forward across adjacent layers so count of directed paths from layer 0 to a last-layer target is in [2, 9]
        src = layer_nodes[0][0]
        target = rng.choice(layer_nodes[-1])
        for _ in range(60):
            edges = set()
            for li in range(len(layer_nodes) - 1):
                for u in layer_nodes[li]:
                    k_out = rng.randint(1, len(layer_nodes[li + 1]))
                    for v in rng.sample(layer_nodes[li + 1], k_out):
                        edges.add((u, v))
            # Optional skip-layer edge in hard mode
            if difficulty == "hard" and len(layer_nodes) >= 4:
                edges.add((rng.choice(layer_nodes[1]), target))
            # Count exact directed paths src -> target via DP (DAG topological order is node index order)
            dp = [0] * total
            dp[src] = 1
            for u in range(total):
                if dp[u]:
                    for a, b in edges:
                        if a == u:
                            dp[b] += dp[u]
            if 2 <= dp[target] <= 9:
                ans_cnt = dp[target]
                break
        else:
            edges = {(src, layer_nodes[1][0]), (src, layer_nodes[1][1]),
                     (layer_nodes[1][0], target), (layer_nodes[1][1], target)}
            ans_cnt = 2
        q = f'How many distinct directed paths lead from "{names[src]}" to "{names[target]}" following the arrows?'
    elif subtype == "causal_verify":
        want_yes = rng.random() < 0.5
        for _ in range(60):
            edges = set()
            for li in range(len(layer_nodes) - 1):
                for u in layer_nodes[li]:
                    for v in layer_nodes[li + 1]:
                        if rng.random() < 0.45:
                            edges.add((u, v))
            # Pick two nodes separated by >= 2 layers
            src = rng.choice(layer_nodes[0] + layer_nodes[1])
            src_layer = next(li for li, grp in enumerate(layer_nodes) if src in grp)
            cand_dsts = [v for li in range(src_layer + 2, len(layer_nodes)) for v in layer_nodes[li]]
            if not cand_dsts:
                continue
            dst = rng.choice(cand_dsts)
            # BFS reachability
            seen, q_bfs = {src}, [src]
            while q_bfs:
                u = q_bfs.pop()
                for a, b in edges:
                    if a == u and b not in seen:
                        seen.add(b); q_bfs.append(b)
            if (dst in seen) == want_yes:
                break
        else:
            src, dst = layer_nodes[0][0], layer_nodes[-1][0]
            edges = {(src, layer_nodes[1][0]), (layer_nodes[1][0], dst)} if want_yes else {(src, layer_nodes[1][0]), (layer_nodes[1][1], dst)}
        ans_yn = "yes" if want_yes else "no"
        q = f'Following the direction of the arrows, can a signal starting at "{names[src]}" reach "{names[dst]}"?'
    else:
        raise ValueError(subtype)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    bw, bh = 1.45, 0.58
    for u, v in sorted(edges):
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax.annotate(
            "", xy=(x2 - bw / 2 - 0.05, y2), xytext=(x1 + bw / 2 + 0.05, y1),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#333333", lw=1.6),
            zorder=2,
        )
    for u, (x, y) in coords.items():
        box = FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.12",
                             facecolor="#e6f2ff", edgecolor="#1f5aa6", linewidth=1.6, zorder=3)
        ax.add_patch(box)
        ax.text(x, y, names[u], ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111111", zorder=4)
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 0.9, max(ys) + 0.9)
    ax.axis("off")
    im = _fig_to_rgb(fig)

    if subtype == "hop_reach":
        q_out, ans_out = _mc(rng, q, ans_name, distractors)
    elif subtype == "path_count":
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans_cnt, _int_distractors(rng, ans_cnt, lo=1))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans_cnt)
    else:
        q_out, ans_out = q + "\n" + PHRASE_INST, ans_yn
    return im, q_out, ans_out, dict(names=names, edges=sorted(edges))


# ---------------------------------------------------------------------------
# Family 4: visual_grid
# ---------------------------------------------------------------------------
COLORS = [("red", "#e41a1c"), ("blue", "#377eb8"), ("green", "#2ca02c"), ("orange", "#ff7f00")]
SHAPES = ["circle", "square", "triangle"]


def _draw_shape(ax, x, y, shape, hex_color):
    from matplotlib.patches import Circle, Rectangle, RegularPolygon
    if shape == "circle":
        ax.add_patch(Circle((x, y), 0.30, facecolor=hex_color, edgecolor="#111111", lw=1.1, zorder=4))
    elif shape == "square":
        ax.add_patch(Rectangle((x - 0.27, y - 0.27), 0.54, 0.54, facecolor=hex_color, edgecolor="#111111", lw=1.1, zorder=4))
    elif shape == "triangle":
        ax.add_patch(RegularPolygon((x, y - 0.03), numVertices=3, radius=0.33, facecolor=hex_color, edgecolor="#111111", lw=1.1, zorder=4))
    elif shape == "star":
        ax.plot([x], [y], marker="*", markersize=22, color="#111111", markeredgecolor="#ffcc00", markeredgewidth=1.2, zorder=5)


def gen_visual_grid(rng, ws, subtype, difficulty, fmt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g = {"easy": 5, "medium": 6, "hard": 7}[difficulty]
    cells = [(r, c) for r in range(g) for c in range(g)]
    grid = {}  # (r, c) -> (color_name, shape_name, hex)

    if subtype == "spatial_conj_count":
        # Place unique black star near interior, then guarantee target count in [1, 5] (avoids blind-0 bias)
        ar, ac = rng.randint(1, g - 2), rng.randint(1, g - 2)
        grid[(ar, ac)] = ("black", "star", "#111111")
        rel = rng.choice(("right", "left", "above", "below"))
        pred = {
            "right": lambda r, c: c > ac,
            "left": lambda r, c: c < ac,
            "above": lambda r, c: r > ar,
            "below": lambda r, c: r < ar,
        }[rel]
        t_col, t_hex = rng.choice(COLORS)
        t_shp = rng.choice(SHAPES)
        in_half = [p for p in cells if p != (ar, ac) and pred(*p)]
        out_half = [p for p in cells if p != (ar, ac) and not pred(*p)]
        max_k = min(6 if difficulty == "hard" else 5, len(in_half))
        target_k = rng.randint(1, max(1, max_k))
        target_cells = set(rng.sample(in_half, target_k))
        for p in target_cells:
            grid[p] = (t_col, t_shp, t_hex)
        # Also place 1..3 distractor copies of (t_col, t_shp) on the WRONG side of the star!
        other_combos = [(cn, ch, sn) for cn, ch in COLORS for sn in SHAPES if (cn, sn) != (t_col, t_shp)]
        n_wrong_side = rng.randint(1, min(4, len(out_half)))
        wrong_cells = set(rng.sample(out_half, n_wrong_side))
        for p in wrong_cells:
            grid[p] = (t_col, t_shp, t_hex)
        # Fill remaining cells with distractor shapes/colors (never adding more target in_half)
        rem_in = [p for p in in_half if p not in target_cells]
        rem_out = [p for p in out_half if p not in wrong_cells]
        for p in rng.sample(rem_in, int(0.65 * len(rem_in))) + rng.sample(rem_out, int(0.60 * len(rem_out))):
            cn, ch, sn = rng.choice(other_combos)
            grid[p] = (cn, sn, ch)
        ans = sum(1 for (r, c), (cn, sn, _) in grid.items() if cn == t_col and sn == t_shp and pred(r, c))
        assert ans == target_k
        rel_txt = {"right": "strictly to the right of", "left": "strictly to the left of",
                   "above": "strictly above", "below": "strictly below"}[rel]
        q = f"How many {t_col} {t_shp}s are located {rel_txt} the black star?"
    elif subtype == "grid_nav":
        dr = rng.choice((-2, -1, 1, 2))
        dc = rng.choice((-2, -1, 1, 2))
        ar = rng.randint(max(0, -dr), min(g - 1, g - 1 - dr))
        ac = rng.randint(max(0, -dc), min(g - 1, g - 1 - dc))
        tr, tc = ar + dr, ac + dc
        grid[(ar, ac)] = ("black", "star", "#111111")
        avail = [p for p in cells if p != (ar, ac)]
        # Populate every cell around target + most other cells
        for p in avail:
            if p == (tr, tc) or rng.random() < 0.72:
                cname, chex = rng.choice(COLORS)
                grid[p] = (cname, rng.choice(SHAPES), chex)
        t_col, t_shp, _ = grid[(tr, tc)]
        ans_label = f"{t_col} {t_shp}"
        v_dir = "up" if dr > 0 else "down"
        h_dir = "right" if dc > 0 else "left"
        q = (f"Starting at the black star, move {abs(dc)} square{'s' if abs(dc)>1 else ''} {h_dir} "
             f"and {abs(dr)} square{'s' if abs(dr)>1 else ''} {v_dir}. What color and shape are in that square?")
        all_labels = [f"{c} {s}" for c, _ in COLORS for s in SHAPES]
    elif subtype == "grid_compare":
        (c1, h1), (c2, h2) = rng.sample(COLORS, 2)
        s1, s2 = rng.choice(SHAPES), rng.choice(SHAPES)
        want_yes = rng.random() < 0.5
        base_k = rng.randint(4, 7) if difficulty == "medium" else rng.randint(6, 10)
        gap = 1 if difficulty == "hard" else rng.choice((1, 2))
        k1, k2 = (base_k + gap, base_k) if want_yes else (base_k, base_k + gap)
        other_pairs = [(c, h, s) for c, h in COLORS for s in SHAPES if (c, s) not in ((c1, s1), (c2, s2))]
        pts = rng.sample(cells, min(len(cells), k1 + k2 + rng.randint(8, 16)))
        for p in pts[:k1]:
            grid[p] = (c1, s1, h1)
        for p in pts[k1:k1 + k2]:
            grid[p] = (c2, s2, h2)
        for p in pts[k1 + k2:]:
            oc, oh, os = rng.choice(other_pairs)
            grid[p] = (oc, os, oh)
        ans_yn = "yes" if want_yes else "no"
        q = f"Are there strictly more {c1} {s1}s than {c2} {s2}s in the grid?"
    else:
        raise ValueError(subtype)

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    ax.set_xlim(0, g); ax.set_ylim(0, g)
    for k in range(g + 1):
        ax.plot([k, k], [0, g], color="#888888", lw=0.9)
        ax.plot([0, g], [k, k], color="#888888", lw=0.9)
    for (r, c), (_, sn, chex) in grid.items():
        _draw_shape(ax, c + 0.5, r + 0.5, sn, chex)
    ax.set_aspect("equal")
    ax.axis("off")
    im = _fig_to_rgb(fig)

    if subtype == "spatial_conj_count":
        if fmt == "letter":
            q_out, ans_out = _mc(rng, q, ans, _int_distractors(rng, ans, lo=0))
        else:
            q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
    elif subtype == "grid_nav":
        q_out, ans_out = _mc(rng, q, ans_label, [x for x in all_labels if x != ans_label])
    else:
        q_out, ans_out = q + "\n" + PHRASE_INST, ans_yn
    return im, q_out, ans_out, dict(grid_size=g)


CONFLICT_PAIRS = [
    ("Winter", "Summer"), ("Antarctica", "Sahara"), ("Mercury", "Jupiter"),
    ("Mouse", "Elephant"), ("Bicycle", "Airplane"), ("Penny", "Dollar"),
    ("Second", "Hour"), ("Small", "Large"), ("Low", "High"), ("Cold", "Hot"),
    ("North Pole", "Equator"), ("Pebble", "Mountain"), ("Whisper", "Thunder"),
    ("Snail", "Cheetah"), ("2015", "2025"), ("Monday", "Sunday"),
]


def gen_visual_verify(rng, ws, subtype, difficulty, fmt):
    """Anti-hallucination & visual-illusion verification family (100% programmatic, balanced counterfactuals)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle

    YESNO_PROMPT = "Please answer yes or no."

    if subtype == "illusion_length":
        # Muller-Lyer or Ponzo line-length illusion with balanced 50/50 yes/no
        want_yes = rng.random() < 0.5
        ask_same = rng.random() < 0.5
        mode = rng.choice(("muller", "ponzo"))
        L_base = rng.uniform(3.2, 4.4)
        delta = rng.uniform(0.45, 0.75) if difficulty == "medium" else rng.uniform(0.28, 0.48)
        if ask_same:
            if want_yes:
                L1 = L2 = L_base
            else:
                if rng.random() < 0.5:
                    L1, L2 = L_base + delta, L_base
                else:
                    L1, L2 = L_base, L_base + delta
            q = "Ignoring the surrounding arrows or lines, are the two horizontal red segments A and B the same length?"
            ans = "yes" if want_yes else "no"
        else:
            if want_yes:
                L1, L2 = L_base + delta, L_base
            else:
                L1, L2 = (L_base, L_base) if rng.random() < 0.5 else (L_base, L_base + delta)
            q = "Ignoring the surrounding arrows or lines, is horizontal red segment A strictly longer than segment B?"
            ans = "yes" if want_yes else "no"

        fig, ax = plt.subplots(figsize=(6.0, 4.2))
        ax.set_xlim(0, 10); ax.set_ylim(0, 7)
        if mode == "muller":
            # Opposite arrowheads to create strong Muller-Lyer bias
            flip = rng.random() < 0.5
            for y, L, lbl, outward in [(4.8, L1, "A", flip), (2.2, L2, "B", not flip)]:
                x0 = 5.0 - L / 2.0
                x1 = 5.0 + L / 2.0
                ax.plot([x0, x1], [y, y], color="#d62728", lw=3.8, solid_capstyle="butt")
                dx = -0.55 if outward else 0.55
                for ang_y in (-0.48, 0.48):
                    ax.plot([x0, x0 + dx], [y, y + ang_y], color="#222222", lw=2.2)
                    ax.plot([x1, x1 - dx], [y, y + ang_y], color="#222222", lw=2.2)
                ax.text(0.8, y, lbl, fontsize=14, fontweight="bold", va="center", ha="center", color="#111111")
        else:
            # Ponzo converging rails
            ax.plot([1.2, 4.3], [0.6, 6.5], color="#333333", lw=2.5)
            ax.plot([8.8, 5.7], [0.6, 6.5], color="#333333", lw=2.5)
            for ry in (1.2, 2.5, 3.8, 5.1, 6.0):
                t = (ry - 0.6) / 5.9
                xl = 1.2 + t * (4.3 - 1.2)
                xr = 8.8 - t * (8.8 - 5.7)
                ax.plot([xl, xr], [ry, ry], color="#bbbbbb", lw=1.0, ls="--")
            for y, L, lbl in [(4.7, L1 * 0.65, "A"), (1.9, L2 * 0.65, "B")]:
                x0, x1 = 5.0 - L / 2.0, 5.0 + L / 2.0
                ax.plot([x0, x1], [y, y], color="#d62728", lw=4.0, solid_capstyle="butt")
                ax.text(0.7, y, lbl, fontsize=14, fontweight="bold", va="center", ha="center", color="#111111")
        ax.axis("off")
        im = _fig_to_rgb(fig)
        return im, q + "\n" + YESNO_PROMPT, ans, dict(mode=mode, L1=round(L1, 3), L2=round(L2, 3))

    if subtype == "illusion_circle":
        # Ebbinghaus size illusion: two central orange circles flanked by large vs small grey circles
        want_yes = rng.random() < 0.5
        ask_same = rng.random() < 0.5
        r_base = rng.uniform(0.58, 0.72)
        delta = rng.uniform(0.14, 0.22) if difficulty == "medium" else rng.uniform(0.09, 0.14)
        if ask_same:
            if want_yes:
                r1 = r2 = r_base
            else:
                r1, r2 = (r_base + delta, r_base) if rng.random() < 0.5 else (r_base, r_base + delta)
            q = "Ignoring the surrounding grey circles, are central colored circles A and B the same size?"
            ans = "yes" if want_yes else "no"
        else:
            if want_yes:
                r1, r2 = r_base + delta, r_base
            else:
                r1, r2 = (r_base, r_base) if rng.random() < 0.5 else (r_base, r_base + delta)
            q = "Ignoring the surrounding grey circles, is central colored circle A strictly larger than central circle B?"
            ans = "yes" if want_yes else "no"

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        ax.set_xlim(0, 10); ax.set_ylim(0, 6)
        big_left = rng.random() < 0.5
        centers = [(2.7, 3.1, r1, "A", big_left), (7.3, 3.1, r2, "B", not big_left)]
        for cx, cy, rc, lbl, big_ring in centers:
            n_flank = 6 if big_ring else 8
            r_flank = 0.72 if big_ring else 0.28
            dist = rc + r_flank + (0.28 if big_ring else 0.22)
            for k in range(n_flank):
                ang = 2 * math.pi * k / n_flank
                ax.add_patch(Circle((cx + dist * math.cos(ang), cy + dist * math.sin(ang)),
                                    r_flank, facecolor="#7f8c8d", edgecolor="#2c3e50", lw=1.2))
            ax.add_patch(Circle((cx, cy), rc, facecolor="#e67e22", edgecolor="#111111", lw=1.6, zorder=5))
            ax.text(cx, 0.45, lbl, fontsize=14, fontweight="bold", ha="center", va="center")
        ax.set_aspect("equal"); ax.axis("off")
        im = _fig_to_rgb(fig)
        return im, q + "\n" + YESNO_PROMPT, ans, dict(r1=round(r1, 3), r2=round(r2, 3))

    if subtype == "illusion_parallel":
        # Cafe-Wall parallel-line illusion vs genuinely tilted divider lines
        want_yes = rng.random() < 0.5
        n_rows = 5 if difficulty == "medium" else 6
        n_cols = 8
        tilt = 0.0 if want_yes else rng.uniform(0.32, 0.52) * rng.choice((-1.0, 1.0))
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.set_xlim(0, n_cols + 1.0); ax.set_ylim(-0.6, n_rows + 0.6)
        offsets = [0.0, 0.35, 0.70, 0.35, 0.0, 0.35]
        for r in range(n_rows):
            off = offsets[r % len(offsets)]
            for c in range(n_cols):
                col = "#1a1a1a" if c % 2 == 0 else "#f8f9fa"
                ax.add_patch(Rectangle((c + off * 0.6, r), 1.0, 1.0, facecolor=col, edgecolor="none"))
        for r in range(1, n_rows):
            dy = tilt if (r % 2 == 1) else -tilt
            ax.plot([0.0, n_cols + 0.8], [r, r + dy], color="#e74c3c", lw=2.4)
        ax.axis("off")
        im = _fig_to_rgb(fig)
        q = "Are all the red horizontal divider lines parallel to each other?"
        ans = "yes" if want_yes else "no"
        return im, q + "\n" + YESNO_PROMPT, ans, dict(tilt=round(tilt, 3))

    if subtype == "chart_conflict":
        # Counterfactual visual-vs-prior bar chart where familiar real-world labels get randomized bar heights
        want_yes = rng.random() < 0.5
        pair_a, pair_b = rng.choice(CONFLICT_PAIRS)
        extra_pairs = rng.sample([p for p in CONFLICT_PAIRS if p != (pair_a, pair_b)], 2)
        labels = [pair_a, pair_b, extra_pairs[0][0], extra_pairs[1][1]]
        rng.shuffle(labels)
        vals = [rng.randint(15, 92) for _ in labels]
        ia, ib = labels.index(pair_a), labels.index(pair_b)
        gap = rng.randint(4, 14) if difficulty == "medium" else rng.randint(2, 6)
        base_v = rng.randint(25, 78)
        if want_yes:
            vals[ia], vals[ib] = base_v + gap, base_v
        else:
            vals[ia], vals[ib] = base_v, base_v + gap

        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        xs = list(range(len(labels)))
        bars = ax.bar(xs, vals, color=rng.sample(["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"], len(labels)), width=0.58)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=11, fontweight="bold")
        ax.set_ylim(0, max(vals) + 18)
        ax.set_ylabel("Measured Index", fontsize=11)
        ax.set_title("Recorded Observation Values", fontsize=12, fontweight="bold")
        ax.grid(axis="y", ls="--", alpha=0.4)
        # In hard mode omit printed bar-top numbers so model must read the y-axis & bar heights visually!
        if difficulty == "medium":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 2.0, str(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
        fig.tight_layout()
        im = _fig_to_rgb(fig)
        q = f"According strictly to the bar chart shown, does {pair_a} have a strictly higher value than {pair_b}?"
        ans = "yes" if want_yes else "no"
        return im, q + "\n" + YESNO_PROMPT, ans, dict(pair=(pair_a, pair_b), va=vals[ia], vb=vals[ib])

    if subtype == "spot_diff_panels":
        # Two side-by-side 4x4 colored shape grids: identical (yes) vs 1 subtle element changed (no)
        want_yes = rng.random() < 0.5
        g = 3 if difficulty == "medium" else 4
        cells = [(r, c) for r in range(g) for c in range(g)]
        k_items = rng.randint(6, g * g - 1)
        chosen = rng.sample(cells, k_items)
        left_grid = {}
        for pos in chosen:
            cname, chex = rng.choice(COLORS)
            sname = rng.choice(SHAPES)
            left_grid[pos] = (cname, sname, chex)
        right_grid = dict(left_grid)
        diff_desc = "none"
        if not want_yes:
            mut_pos = rng.choice(chosen)
            oc, os, oh = right_grid[mut_pos]
            if rng.random() < 0.5:
                nc, nh = rng.choice([(c, h) for c, h in COLORS if c != oc])
                right_grid[mut_pos] = (nc, os, nh)
                diff_desc = f"color@{mut_pos}"
            else:
                ns = rng.choice([s for s in SHAPES if s != os])
                right_grid[mut_pos] = (oc, ns, oh)
                diff_desc = f"shape@{mut_pos}"

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.0))
        for ax, gd, title in [(ax1, left_grid, "Left Panel"), (ax2, right_grid, "Right Panel")]:
            ax.set_xlim(0, g); ax.set_ylim(0, g)
            for k in range(g + 1):
                ax.plot([k, k], [0, g], color="#888888", lw=0.9)
                ax.plot([0, g], [k, k], color="#888888", lw=0.9)
            for (r, c), (_, sn, chex) in gd.items():
                _draw_shape(ax, c + 0.5, r + 0.5, sn, chex)
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_aspect("equal"); ax.axis("off")
        fig.tight_layout()
        im = _fig_to_rgb(fig)
        q = "Are the Left Panel and the Right Panel completely identical in every cell (same shapes, colors, and positions)?"
        ans = "yes" if want_yes else "no"
        return im, q + "\n" + YESNO_PROMPT, ans, dict(diff=diff_desc)

    if subtype == "stroop_count_verify":
        # Cluttered colored shapes with misleading Stroop text labels printed on top
        t_col, t_hex = rng.choice(COLORS)
        t_shp = rng.choice(SHAPES)
        n_target = rng.randint(2, 5) if difficulty == "medium" else rng.randint(3, 7)
        n_dist = rng.randint(6, 10) if difficulty == "medium" else rng.randint(8, 13)
        items = [(t_col, t_shp, t_hex)] * n_target
        others = [(c, s, h) for c, h in COLORS for s in SHAPES if not (c == t_col and s == t_shp)]
        for _ in range(n_dist):
            items.append(rng.choice(others))
        rng.shuffle(items)

        fig, ax = plt.subplots(figsize=(6.0, 4.6))
        ax.set_xlim(0, 6); ax.set_ylim(0, 4.6)
        # Place non-overlapping positions on a jittered grid
        slots = [(x + 0.65, y + 0.65) for x in range(5) for y in range(4)]
        rng.shuffle(slots)
        for (px, py), (cn, sn, ch) in zip(slots, items):
            jx = px + rng.uniform(-0.15, 0.15)
            jy = py + rng.uniform(-0.15, 0.15)
            _draw_shape(ax, jx, jy, sn, ch)
        # Add misleading Stroop header / distractor text (conflicting color name & wrong number!)
        wrong_n = n_target + rng.choice((-2, -1, 1, 2))
        if wrong_n < 1:
            wrong_n = n_target + 2
        wrong_col, wrong_hex = rng.choice([(c, h) for c, h in COLORS if c != t_col])
        ax.text(3.0, 4.35, f"Note: {wrong_col.upper()} = {wrong_n}", fontsize=12, fontweight="bold",
                ha="center", va="center", color=t_hex,
                bbox=dict(boxstyle="round,pad=0.2", fc="#f9f9f9", ec="#cccccc"))
        ax.set_aspect("equal"); ax.axis("off")
        im = _fig_to_rgb(fig)

        if fmt == "number":
            q = f"Ignoring any text note, how many {t_col} {t_shp}s are drawn in the image?"
            return im, q + "\n" + NUMBER_INST, str(n_target), dict(n_target=n_target, wrong_n=wrong_n)
        want_yes = rng.random() < 0.5
        asked_k = n_target if want_yes else wrong_n
        q = f"Ignoring any text note, are there exactly {asked_k} {t_col} {t_shp}s drawn in the image?"
        ans = "yes" if want_yes else "no"
        return im, q + "\n" + YESNO_PROMPT, ans, dict(n_target=n_target, asked_k=asked_k)

    raise ValueError(subtype)


GENERATORS = {
    "multi_chart": gen_multi_chart,
    "geom_visual": gen_geom_visual,
    "diagram_flow": gen_diagram_flow,
    "visual_grid": gen_visual_grid,
    "visual_verify": gen_visual_verify,
}


def all_spec_tuples():
    out = []
    for fam, sub, diffs, fmts in SPECS:
        for d in diffs:
            for f in fmts:
                out.append((fam, sub, d, f))
    return out


def generate_item(rng, ws, fam, sub, diff, fmt):
    return GENERATORS[fam](rng, ws, sub, diff, fmt)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_screen(out_dir: str, per_spec: int, seed: int):
    out = Path(out_dir)
    assert not (out / "items.json").exists(), f"already exists: {out}"
    (out / "images").mkdir(parents=True, exist_ok=True)
    ws = load_words()
    rng = random.Random(seed)
    rows = []
    idx = 0
    for fam, sub, diff, fmt in all_spec_tuples():
        spec_key = f"{fam}|{sub}|{diff}|{fmt}"
        for k in range(per_spec):
            im, q, ans, meta = generate_item(rng, ws, fam, sub, diff, fmt)
            path = out / "images" / f"S{idx:05d}.png"
            im.save(path)
            rows.append(dict(
                qid=f"{spec_key}:{k:03d}",
                spec=spec_key,
                kind=f"{fam}:{sub}",
                family=fam,
                subtype=sub,
                difficulty=diff,
                image_path=str(path),
                question=q,
                answer_type=fmt,
                answers=[ans],
            ))
            idx += 1
    (out / "items.json").write_text(json.dumps(rows, indent=1) + "\n")
    summary = dict(
        seed=seed,
        n_specs=len(all_spec_tuples()),
        per_spec=per_spec,
        total=len(rows),
        by_family=dict(Counter(r["family"] for r in rows)),
        by_format=dict(Counter(r["answer_type"] for r in rows)),
        items_sha256=sha(out / "items.json"),
        code_sha256=sha(Path(__file__)),
    )
    (out / "meta.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def self_check():
    ws = load_words()
    rng = random.Random(12345)
    tuples = all_spec_tuples()
    for fam, sub, diff, fmt in tuples:
        im, q, ans, _ = generate_item(rng, ws, fam, sub, diff, fmt)
        assert isinstance(im, Image.Image) and im.size[0] >= 200 and im.size[1] >= 200
        assert isinstance(q, str) and len(q) > 20
        assert isinstance(ans, str) and len(ans) >= 1
        if fmt == "letter":
            assert ans in ("A", "B", "C", "D")
        elif fmt == "yesno":
            assert ans in ("yes", "no")
        elif fmt == "number":
            int(ans)
    print(f"SELF_CHECK PASS: {len(tuples)} specs rendered cleanly.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self_check")
    bs = sub.add_parser("build_screen")
    bs.add_argument("out")
    bs.add_argument("--per_spec", type=int, default=12)
    bs.add_argument("--seed", type=int, default=2026120210)
    a = p.parse_args()
    if a.cmd == "self_check":
        self_check()
    elif a.cmd == "build_screen":
        build_screen(a.out, a.per_spec, a.seed)


if __name__ == "__main__":
    main()
