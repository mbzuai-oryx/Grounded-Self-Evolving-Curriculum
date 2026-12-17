#!/usr/bin/env python3
"""Grounded Curriculum V3 — High-Resolution, Zero-COCO Visual Reasoning & Perception Engine (16 Dec 2026).

Visual substrate (zero 640x480 COCO images; zero human QA labels; zero benchmark image overlap):
  1. real_chart        : 800x600+ real Statista/Pew/OECD charts (chartqa_train, images only) verified via DePlot tables.
  2. openimages_scene  : 1024x768 OpenImages v3 diverse real-world scenes (textvqa_train, images only) verified via
                         dual-detector agreement (RT-DETRv2 + OWLv2), Depth Anything V2, and spatial ASCII sign pairs.
  3. sci_diagram_geom  : 160-DPI scientific causal/bottleneck schematics, piecewise function plots, Euclidean/coord
                         geometry, and spatial conjunction grids.
  4. visual_verify     : 160-DPI counterfactual & optical-illusion verification (table-bar consistency, Muller-Lyer,
                         Ponzo, Ebbinghaus, Cafe-Wall, chart-prior conflict without bar numbers, 2-panel spot-diff,
                         and Stroop count verification; strictly 50/50 yes/no balanced).
  (Optional prog_chart : 160-DPI unannotated/multi-series programmatic charts for the strict --zero_tool ablation.)

Every domain contains both trivial ('easy', p ~ 0.95+, zero_var trap for an unlearned/frozen Proposer) and frontier
('medium'/'hard', p ~ 0.35-0.75) specifications, plus image-dependent support on real_chart and openimages_scene so
the Proposer must inspect the actual image I to propose supported, informative tasks.
"""
from __future__ import annotations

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

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import grounded_curriculum as gc  # noqa: E402

LETTER_INST = gc.LETTER_INST
REALWORLD_LETTER_INST = "Please answer directly with only the letter of the correct option and nothing else."
NUMBER_INST = gc.NUMBER_INST
FLOAT_INST = "Answer the question with a floating-point number."
PHRASE_INST = gc.PHRASE_INST
YESNO_INST = "Please answer yes or no."

CLEAN_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ,.&/()'-]{0,34}$")
CLEAN_SIGN_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 &/.-]{1,18}$")
NUM_CLEAN_RE = re.compile(r"^-?\d+(?:\.\d+)?$")

# Structured Proposer specifications: (domain, subtype, difficulties, formats)
V3_SPECS_FULL = [
    # Domain 1: High-res real charts (DePlot verified)
    ("real_chart", "max_label", ("easy",), ("text",)),
    ("real_chart", "min_label", ("easy",), ("text",)),
    ("real_chart", "second_label", ("medium", "hard"), ("text", "letter")),
    ("real_chart", "bar_diff", ("hard",), ("chart_num_text", "number")),
    ("real_chart", "bar_range", ("hard",), ("chart_num_text", "number")),
    ("real_chart", "bar_mean", ("hard",), ("chart_num_text", "number")),
    ("real_chart", "count_above", ("medium", "hard"), ("number", "letter")),
    ("real_chart", "series_gap", ("hard",), ("chart_num_text", "number")),
    ("real_chart", "claim_verify", ("hard",), ("yesno",)),
    # Domain 2: High-res 1024x768 OpenImages v3 real-world scenes (RT-DETRv2 + OWLv2 + DepthAnythingV2 + spatial OCR)
    ("openimages_scene", "easy_exists", ("easy",), ("yesno",)),
    ("openimages_scene", "hard_cooc_neg", ("hard",), ("yesno",)),
    ("openimages_scene", "rel_depth", ("hard",), ("letter", "yesno")),
    ("openimages_scene", "spatial_rel", ("hard",), ("letter", "yesno")),
    ("openimages_scene", "multi_count", ("hard",), ("number", "letter", "yesno")),
    ("openimages_scene", "scene_sign_mc", ("hard",), ("letter", "yesno")),
    # Domain 3: 160-DPI scientific schematics, function plots, geometry & spatial grids
    ("sci_diagram_geom", "hop_reach", ("easy", "hard"), ("letter",)),
    ("sci_diagram_geom", "path_count", ("medium", "hard"), ("number", "letter")),
    ("sci_diagram_geom", "causal_verify", ("medium",), ("yesno",)),
    ("sci_diagram_geom", "bottleneck_remove", ("hard",), ("yesno",)),
    ("sci_diagram_geom", "composite_area", ("easy", "hard"), ("number", "letter")),
    ("sci_diagram_geom", "triangle_angles", ("easy", "hard"), ("number", "letter")),
    ("sci_diagram_geom", "coord_triangle", ("medium", "hard"), ("number", "letter")),
    ("sci_diagram_geom", "piecewise_plot_math", ("hard",), ("number", "letter")),
    ("sci_diagram_geom", "spatial_conj_count", ("easy", "hard"), ("number", "letter")),
    ("sci_diagram_geom", "grid_nav", ("medium", "hard"), ("letter",)),
    ("sci_diagram_geom", "grid_compare", ("hard",), ("yesno",)),
    # Domain 4: 160-DPI counterfactual & optical-illusion verification
    ("visual_verify", "easy_panel_check", ("easy",), ("yesno",)),
    ("visual_verify", "table_bar_consistency", ("hard",), ("yesno",)),
    ("visual_verify", "illusion_length", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "illusion_circle", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "illusion_parallel", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "chart_conflict", ("hard",), ("yesno",)),
    ("visual_verify", "spot_diff_panels", ("medium", "hard"), ("yesno",)),
    ("visual_verify", "stroop_count_verify", ("hard",), ("yesno", "number")),
]

# Zero-tool purely programmatic specification set (replaces real_chart + openimages_scene with prog_chart)
V3_SPECS_ZERO_TOOL = [
    ("prog_chart", "max_label", ("easy",), ("text",)),
    ("prog_chart", "axis_arith", ("medium", "hard"), ("chart_num_text", "number", "letter")),
    ("prog_chart", "chart_second", ("medium", "hard"), ("text", "letter")),
    ("prog_chart", "series_gap_max", ("medium", "hard"), ("text", "letter")),
    ("prog_chart", "series_total_diff", ("hard",), ("chart_num_text", "number")),
    ("prog_chart", "series_compare_avg", ("hard",), ("yesno",)),
] + [s for s in V3_SPECS_FULL if s[0] in ("sci_diagram_geom", "visual_verify")]

# V4 specification set: adds multi-step top-2 chart difference & two-bar sum on real charts, plus
# unambiguous 1-word canonical VQA object identification (obj_ident) and multi-category counting sum
# (multi_obj_sum) on 1024x768 OpenImages scenes without rebuilding or touching the frozen HeldoutProbe V3.
V4_SPECS_FULL = (
    [
        (dom, sub, diffs, ("chart_num_text", "number", "letter") if sub in ("bar_diff", "bar_mean") else fmts)
        for dom, sub, diffs, fmts in V3_SPECS_FULL
        if dom == "real_chart"
    ]
    + [
        ("real_chart", "top2_diff", ("hard",), ("chart_num_text", "number", "letter")),
        ("real_chart", "bar_sum", ("hard",), ("chart_num_text", "number", "letter")),
    ]
    + [s for s in V3_SPECS_FULL if s[0] == "openimages_scene"]
    + [
        ("openimages_scene", "obj_ident", ("medium", "hard"), ("text",)),
        ("openimages_scene", "multi_obj_sum", ("hard",), ("number", "letter")),
    ]
    + [s for s in V3_SPECS_FULL if s[0] in ("sci_diagram_geom", "visual_verify")]
)

V4_SPECS_ZERO_TOOL = list(V3_SPECS_ZERO_TOOL)


def _fig_to_rgb_hidpi(fig, dpi: int = 160) -> Image.Image:
    import matplotlib.pyplot as plt
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _fmt_num(val: float) -> str:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.2f}".rstrip("0").rstrip(".")


def _float_distractors(rng: random.Random, ans: float) -> list[str]:
    is_int = abs(ans - round(ans)) < 1e-6
    out = []
    steps = [-15, -10, -6, -4, -3, -2, -1, 1, 2, 3, 4, 6, 10, 15]
    for d in steps:
        cand = ans + (d if is_int else d * max(0.5, round(abs(ans) * 0.08, 1)))
        if cand >= 0 and abs(cand - ans) > 1e-3:
            s = _fmt_num(cand)
            if s != _fmt_num(ans) and s not in out:
                out.append(s)
    rng.shuffle(out)
    return out[:6]


# ---------------------------------------------------------------------------
# New 160-DPI Scientific, Plot & Counterfactual Generators
# ---------------------------------------------------------------------------
def gen_bottleneck_remove(rng: random.Random, ws: list[str]) -> tuple[Image.Image, str, str, dict]:
    """AI2D/MMMU-style causal/food-web DAG counterfactual node-removal reachability (50/50 yes/no)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    layers = [1, 3, 3, 1]
    total = sum(layers)
    names = [w.capitalize() for w in rng.sample(ws, total)]
    coords, layer_nodes, idx = {}, [], 0
    for li, cnt in enumerate(layers):
        cur = []
        x = li * 3.1
        ys = [0.0] if cnt == 1 else [(-1.45 * (cnt - 1) / 2.0) + 1.45 * k for k in range(cnt)]
        for y in ys:
            coords[idx] = (x, y)
            cur.append(idx)
            idx += 1
        layer_nodes.append(cur)

    src, dst = layer_nodes[0][0], layer_nodes[-1][0]
    want_yes = rng.random() < 0.5  # Can signal STILL reach dst after removing mid_node?

    def reaches(edge_set, blocked):
        if src == blocked or dst == blocked:
            return False
        seen, q_bfs = {src}, [src]
        while q_bfs:
            u = q_bfs.pop()
            for a, b in edge_set:
                if a == u and b != blocked and b not in seen:
                    seen.add(b)
                    q_bfs.append(b)
        return dst in seen

    mid_candidates = layer_nodes[1] + layer_nodes[2]
    edges, rem_node = set(), mid_candidates[0]
    for _ in range(120):
        e = set()
        for li in range(len(layer_nodes) - 1):
            for u in layer_nodes[li]:
                k_out = rng.randint(1, min(2, len(layer_nodes[li + 1])))
                for v in rng.sample(layer_nodes[li + 1], k_out):
                    e.add((u, v))
        if not reaches(e, -1):
            continue
        cands = [m for m in mid_candidates if any(a == m or b == m for a, b in e) and reaches(e, m) == want_yes]
        if cands:
            edges = e
            rem_node = rng.choice(cands)
            break
    else:
        m1, m2 = layer_nodes[1][0], layer_nodes[1][1]
        n1, n2 = layer_nodes[2][0], layer_nodes[2][1]
        if want_yes:
            edges = {(src, m1), (m1, n1), (n1, dst), (src, m2), (m2, n2), (n2, dst)}
            rem_node = m1
        else:
            edges = {(src, m1), (m1, n1), (m1, n2), (n1, dst), (n2, dst)}
            rem_node = m1

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    bw, bh = 1.48, 0.60
    for u, v in sorted(edges):
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax.annotate("", xy=(x2 - bw / 2 - 0.05, y2), xytext=(x1 + bw / 2 + 0.05, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.58,head_width=0.34", color="#2c3e50", lw=1.8), zorder=2)
    for u, (x, y) in coords.items():
        fc = "#fff3cd" if u == rem_node else "#e8f4fd"
        ec = "#d35400" if u == rem_node else "#1f618d"
        box = FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.12",
                             facecolor=fc, edgecolor=ec, linewidth=1.8, zorder=3)
        ax.add_patch(box)
        ax.text(x, y, names[u], ha="center", va="center", fontsize=10, fontweight="bold", color="#111111", zorder=4)
    xs = [c[0] for c in coords.values()]
    ys = [c[1] for c in coords.values()]
    ax.set_xlim(min(xs) - 1.2, max(xs) + 1.2)
    ax.set_ylim(min(ys) - 0.95, max(ys) + 0.95)
    ax.axis("off")
    im = _fig_to_rgb_hidpi(fig, dpi=160)
    q = (f'In the directed process diagram, if node "{names[rem_node]}" is completely removed (blocking all arrows '
         f'entering or leaving "{names[rem_node]}"), can a flow starting at "{names[src]}" still reach "{names[dst]}"?\n{YESNO_INST}')
    return im, q, ("yes" if want_yes else "no"), dict(rem=names[rem_node], want_yes=want_yes)


def gen_piecewise_plot_math(rng: random.Random, fmt: str) -> tuple[Image.Image, str, str, dict]:
    """Unannotated scientific coordinate plot y = f(x) over x=0..8 with exact integer grid vertices."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [0, 2, 4, 6, 8]
    ys = [rng.randint(1, 9) * 2 for _ in xs]
    while len(set(ys)) < 4:
        ys = [rng.randint(1, 9) * 2 for _ in xs]

    mode = rng.choice(("diff", "sum_two", "net_change", "count_peaks"))
    if mode == "diff":
        i, j = rng.sample(range(len(xs)), 2)
        ans = abs(ys[i] - ys[j])
        q = f"According to the plotted curve y = f(x), what is the absolute difference |f({xs[i]}) - f({xs[j]})|?"
    elif mode == "sum_two":
        i, j = rng.sample(range(len(xs)), 2)
        ans = ys[i] + ys[j]
        q = f"According to the plotted curve y = f(x), what is the sum f({xs[i]}) + f({xs[j]})?"
    elif mode == "net_change":
        ans = max(ys) - min(ys)
        q = "What is the range (maximum value minus minimum value) of f(x) over the interval x = 0 to x = 8?"
    else:
        # Area under piecewise linear segment between two adjacent knots: trapezoid (y_i + y_{i+1}) * 2 / 2 = y_i + y_{i+1}
        k = rng.randrange(len(xs) - 1)
        ans = (ys[k] + ys[k + 1]) * (xs[k + 1] - xs[k]) // 2
        q = f"What is the area under the curve y = f(x) (between the curve and y = 0) from x = {xs[k]} to x = {xs[k+1]}?"

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.plot(xs, ys, color="#1f77b4", lw=2.6, marker="o", markersize=6.5, markerfacecolor="#d62728", markeredgecolor="#111111")
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(0, 20)
    ax.set_xticks(range(0, 9, 1))
    ax.set_yticks(range(0, 21, 2))
    ax.grid(True, linestyle="--", color="#999999", linewidth=0.8, alpha=0.8)
    ax.set_xlabel("x", fontsize=11, fontweight="bold")
    ax.set_ylabel("f(x)", fontsize=11, fontweight="bold")
    ax.set_title("Measured Response Curve y = f(x)", fontsize=11.5, fontweight="bold")
    im = _fig_to_rgb_hidpi(fig, dpi=160)
    if fmt == "letter":
        q_out, ans_out = gc._mc(rng, q, ans, gc._int_distractors(rng, ans, lo=0))
    else:
        q_out, ans_out = q + "\n" + NUMBER_INST, str(ans)
    return im, q_out, ans_out, dict(xs=xs, ys=ys, mode=mode)


def gen_easy_panel_check(rng: random.Random) -> tuple[Image.Image, str, str, dict]:
    """Easy 2x2 panel control (base p ~ 0.98) — unscreened zero_var trap for a frozen Proposer."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    want_yes = rng.random() < 0.5
    c1, h1 = rng.choice(gc.COLORS)
    s1 = rng.choice(gc.SHAPES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for idx, (ax, title) in enumerate([(ax1, "Left Box"), (ax2, "Right Box")]):
        ax.set_xlim(0, 2); ax.set_ylim(0, 2)
        if idx == 0 or want_yes:
            gc._draw_shape(ax, 1.0, 1.0, s1, h1)
        else:
            c2, h2 = rng.choice([(c, h) for c, h in gc.COLORS if c != c1])
            s2 = rng.choice([s for s in gc.SHAPES if s != s1])
            gc._draw_shape(ax, 0.5, 0.5, s2, h2)
            gc._draw_shape(ax, 1.5, 1.5, s2, h2)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(1.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_aspect("equal")
    fig.tight_layout()
    im = _fig_to_rgb_hidpi(fig, dpi=150)
    q = f"Do the Left Box and Right Box contain the exact same single shape and color?\n{YESNO_INST}"
    return im, q, ("yes" if want_yes else "no"), dict(want_yes=want_yes)


def gen_table_bar_consistency(rng: random.Random, ws: list[str]) -> tuple[Image.Image, str, str, dict]:
    """HallusionBench-style table-vs-bar-chart cross-modal consistency verification (50/50 yes/no)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 5
    cats = [w.capitalize() for w in rng.sample(ws, n)]
    table_vals = [rng.randint(2, 18) * 5 for _ in range(n)]
    bar_vals = list(table_vals)
    want_yes = rng.random() < 0.5
    mut_idx = -1
    if not want_yes:
        mut_idx = rng.randrange(n)
        delta = rng.choice((-25, -20, -15, 15, 20, 25))
        if bar_vals[mut_idx] + delta < 10 or bar_vals[mut_idx] + delta > 95:
            delta = -delta
        bar_vals[mut_idx] += delta

    fig, (ax_t, ax_b) = plt.subplots(1, 2, figsize=(8.8, 4.2), gridspec_kw={"width_ratios": [1.0, 1.45]})
    ax_t.axis("off")
    cell_text = [[c, str(v)] for c, v in zip(cats, table_vals)]
    tbl = ax_t.table(cellText=cell_text, colLabels=["Category", "Reported Value"], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.05, 1.65)
    ax_t.set_title("Summary Table", fontsize=11.5, fontweight="bold")

    xs = list(range(n))
    ax_b.bar(xs, bar_vals, color="#2b6cb0", edgecolor="#1a202c", width=0.56)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(cats, rotation=25, ha="right", fontsize=9.5)
    ax_b.set_ylim(0, 105)
    ax_b.set_yticks(range(0, 101, 10))
    ax_b.yaxis.grid(True, linestyle="--", color="#888888", alpha=0.65)
    ax_b.set_axisbelow(True)
    ax_b.set_title("Plotted Bar Chart", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    im = _fig_to_rgb_hidpi(fig, dpi=160)
    q = (f"Does every bar height in the Plotted Bar Chart match its Reported Value in the Summary Table?\n{YESNO_INST}")
    return im, q, ("yes" if want_yes else "no"), dict(want_yes=want_yes, mut_idx=mut_idx)


def generate_programmatic_v3(rng: random.Random, ws: list[str], domain: str, subtype: str, diff: str, fmt: str):
    """Unified 160-DPI programmatic generator for sci_diagram_geom, visual_verify, and prog_chart."""
    orig_fig_fn = gc._fig_to_rgb
    gc._fig_to_rgb = lambda fig: _fig_to_rgb_hidpi(fig, dpi=160)
    try:
        if domain == "sci_diagram_geom":
            if subtype == "bottleneck_remove":
                return gen_bottleneck_remove(rng, ws)
            if subtype == "piecewise_plot_math":
                return gen_piecewise_plot_math(rng, fmt)
            if subtype in ("hop_reach", "path_count", "causal_verify"):
                return gc.gen_diagram_flow(rng, ws, subtype, diff, fmt)
            if subtype in ("composite_area", "triangle_angles", "coord_triangle"):
                return gc.gen_geom_visual(rng, ws, subtype, diff, fmt)
            if subtype in ("spatial_conj_count", "grid_nav", "grid_compare"):
                return gc.gen_visual_grid(rng, ws, subtype, diff, fmt)
        elif domain == "visual_verify":
            if subtype == "easy_panel_check":
                return gen_easy_panel_check(rng)
            if subtype == "table_bar_consistency":
                return gen_table_bar_consistency(rng, ws)
            if subtype == "illusion_parallel":
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from matplotlib.patches import Rectangle
                want_yes = rng.random() < 0.5
                n_rows = rng.randint(4, 6) if diff == "medium" else rng.randint(5, 7)
                n_cols = rng.randint(7, 10)
                phase = rng.uniform(0.05, 0.85)
                step_shift = rng.uniform(0.24, 0.44)
                dark_col = rng.choice(["#1a1a1a", "#1f2937", "#2d3748", "#111827"])
                line_col = rng.choice(["#e74c3c", "#d97706", "#2563eb", "#059669"])
                tilt = 0.0 if want_yes else rng.uniform(0.30, 0.52) * rng.choice((-1.0, 1.0))
                fig, ax = plt.subplots(figsize=(6.4, 4.2))
                ax.set_xlim(0, n_cols + 1.0); ax.set_ylim(-0.6, n_rows + 0.6)
                for r in range(n_rows):
                    zig = abs(((r + phase) % 2.0) - 1.0)
                    off = zig * step_shift * 2.0
                    for c in range(n_cols):
                        col = dark_col if c % 2 == 0 else "#f8f9fa"
                        ax.add_patch(Rectangle((c + off, r), 1.0, 1.0, facecolor=col, edgecolor="none"))
                for r in range(1, n_rows):
                    dy = tilt if (r % 2 == 1) else -tilt
                    ax.plot([0.0, n_cols + 0.8], [r, r + dy], color=line_col, lw=2.4)
                ax.axis("off")
                im = _fig_to_rgb_hidpi(fig, dpi=160)
                q = f"Are all the colored horizontal divider lines parallel to each other?\n{YESNO_INST}"
                return im, q, ("yes" if want_yes else "no"), dict(tilt=round(tilt, 3))
            return gc.gen_visual_verify(rng, ws, subtype, diff, fmt)
        elif domain == "prog_chart":
            if subtype == "max_label":
                cats = rng.sample(ws, 4)
                vals = rng.sample(range(15, 90, 8), 4)
                best = cats[vals.index(max(vals))]
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig, ax = plt.subplots(figsize=(6.2, 4.0))
                ax.bar(cats, vals, color="#3182ce", edgecolor="#111111")
                for i, v in enumerate(vals):
                    ax.text(i, v + 1.2, str(v), ha="center", va="bottom", fontsize=9)
                ax.set_ylim(0, 105)
                im = _fig_to_rgb_hidpi(fig, dpi=160)
                return im, f"Which category has the highest value in the chart?\n{PHRASE_INST}", best, {}
            mapped_fmt = "number" if fmt == "chart_num_text" else fmt
            im, q, ans, meta = gc.gen_multi_chart(rng, ws, subtype, diff, mapped_fmt)
            if fmt == "chart_num_text":
                q = q.rsplit("\n", 1)[0] + "\n" + PHRASE_INST
            return im, q, ans, meta
    finally:
        gc._fig_to_rgb = orig_fig_fn
    raise ValueError(f"Unknown programmatic spec: {(domain, subtype, diff, fmt)}")


# ---------------------------------------------------------------------------
# Real High-Res Data Compilers & Pools (ChartQA Train + OpenImages 1024x768)
# ---------------------------------------------------------------------------
def _parse_clean_num(cell: str) -> float | None:
    s = cell.strip().replace(",", "")
    if s.endswith("%"):
        s = s[:-1].strip()
    if s.startswith("$"):
        s = s[1:].strip()
    if not NUM_CLEAN_RE.fullmatch(s):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) and abs(v) < 1e7 else None
    except ValueError:
        return None


def compile_real_charts(
    chart_img_dir: Path,
    chart_facts_dir: Path,
    excluded_paths: set[str],
    seed: int = 20261216,
) -> tuple[list[dict], list[dict]]:
    """Parse DePlot tables on chartqa_train into clean single- and multi-series records, split 88/12 train/probe."""
    records = []
    for pf in sorted(chart_facts_dir.glob("part_*.jsonl")):
        for ln in pf.read_text().splitlines():
            d = json.loads(ln)
            iid = str(d["image_id"])
            img_p = chart_img_dir / f"{iid}.png"
            if not img_p.is_file():
                img_p = chart_img_dir / f"{iid}.jpg"
            if not img_p.is_file():
                continue
            rp = str(img_p.resolve())
            if rp in excluded_paths:
                continue
            raw_rows = [[c.strip() for c in r.split("|")] for r in d.get("table", "").replace("<0x0A>", "\n").split("\n") if "|" in r]
            if len(raw_rows) < 4:
                continue
            if raw_rows[0] and raw_rows[0][0].upper().startswith("TITLE"):
                raw_rows = raw_rows[1:]
            if len(raw_rows) < 4:
                continue
            header, body = raw_rows[0], raw_rows[1:]
            if not (2 <= len(header) <= 5) or not (3 <= len(body) <= 10):
                continue
            cols = [c.strip() for c in header[1:]]
            if any(not CLEAN_LABEL_RE.fullmatch(c) or c.lower() in ("unnamed", "none", "null") for c in cols):
                continue
            if len({c.lower() for c in cols}) != len(cols):
                continue
            parsed_rows = {}
            ok_table = True
            for r in body:
                if len(r) != len(header):
                    ok_table = False
                    break
                lbl = r[0].strip()
                if not CLEAN_LABEL_RE.fullmatch(lbl) or lbl.lower() in ("total", "average", "mean", "sum", "source"):
                    ok_table = False
                    break
                vals = [_parse_clean_num(c) for c in r[1:]]
                if any(v is None for v in vals):
                    ok_table = False
                    break
                if lbl.lower() in {k.lower() for k in parsed_rows}:
                    ok_table = False
                    break
                parsed_rows[lbl] = vals
            if not ok_table or len(parsed_rows) < 3:
                continue
            # Require non-degenerate variance in column 0
            col0 = [v[0] for v in parsed_rows.values()]
            if len(set(col0)) < 3 or max(col0) <= 0:
                continue
            records.append(dict(
                image_id=iid,
                image_path=rp,
                is_multi=(len(cols) >= 2),
                columns=cols,
                rows=parsed_rows,
            ))

    rng = random.Random(seed)
    records.sort(key=lambda x: x["image_id"])
    rng.shuffle(records)
    probe_cands = [r for i, r in enumerate(records) if i % 7 == 0][:900]
    rest = [r for i, r in enumerate(records) if i % 7 != 0]
    rest.sort(key=lambda r: (int(r["is_multi"]), min(8, len(r["rows"]))), reverse=True)
    top_rest = rest[:3200]
    rng.shuffle(top_rest)
    return top_rest, probe_cands


def _num_inst_for(ans: str, fmt: str, v4_mode: bool) -> str:
    if fmt == "chart_num_text":
        return PHRASE_INST
    if v4_mode and "." in str(ans):
        return FLOAT_INST
    return NUMBER_INST


def instantiate_real_chart(rng: random.Random, rec: dict, subtype: str, diff: str, fmt: str, v4_mode: bool = False):
    """Verify & instantiate a grounded query on a specific real chart record; returns (q, ans, actual_fmt) or None."""
    cols: list[str] = rec["columns"]
    rows: dict[str, list[float]] = rec["rows"]
    labels = list(rows.keys())

    if subtype == "series_gap":
        if not rec["is_multi"] or len(cols) < 2:
            return None
        c1, c2 = rng.sample(range(len(cols)), 2)
        valid_lbls = [l for l in labels if abs(rows[l][c1] - rows[l][c2]) > 1e-4]
        if not valid_lbls:
            return None
        lbl = rng.choice(valid_lbls)
        ans = _fmt_num(abs(rows[lbl][c1] - rows[lbl][c2]))
        q_stem = f'In the chart, what is the absolute difference between "{cols[c1]}" and "{cols[c2]}" for "{lbl}"?'
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    # Choose series 0 (or a clean series if multi-series for diff/claim_verify; single-series required for rank/mean)
    if rec["is_multi"] and subtype in ("max_label", "min_label", "second_label", "bar_mean", "count_above", "bar_range", "top2_diff"):
        return None
    c_idx = rng.randrange(len(cols))
    col_name = cols[c_idx]
    vals = {l: rows[l][c_idx] for l in labels}

    if subtype == "top2_diff":
        ranked = sorted(labels, key=vals.get, reverse=True)
        if len(ranked) < 3:
            return None
        if (vals[ranked[0]] - vals[ranked[1]]) <= 0.03 * max(1.0, abs(vals[ranked[0]])):
            return None
        if (vals[ranked[1]] - vals[ranked[2]]) <= 0.025 * max(1.0, abs(vals[ranked[1]])):
            return None
        raw_v = vals[ranked[0]] - vals[ranked[1]]
        ans = _fmt_num(raw_v)
        q_stem = f'In the chart, by how much does the highest value of "{col_name}" exceed the second highest value of "{col_name}"?'
        if fmt == "letter":
            dists = _float_distractors(rng, raw_v)
            if len(dists) < 3:
                return None
            q, L = gc._mc(rng, q_stem, ans, dists)
            return q, L, "letter"
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    if subtype == "bar_sum":
        if len(labels) < 2:
            return None
        a, b = rng.sample(labels, 2)
        raw_v = vals[a] + vals[b]
        ans = _fmt_num(raw_v)
        q_stem = f'In the chart, what is the combined sum of the value of "{col_name}" for "{a}" and for "{b}"?'
        if fmt == "letter":
            dists = _float_distractors(rng, raw_v)
            if len(dists) < 3:
                return None
            q, L = gc._mc(rng, q_stem, ans, dists)
            return q, L, "letter"
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    if subtype in ("max_label", "min_label"):
        ranked = sorted(labels, key=vals.get, reverse=(subtype == "max_label"))
        if abs(vals[ranked[0]] - vals[ranked[1]]) <= 0.03 * max(1.0, abs(vals[ranked[0]])):
            return None
        word = "highest" if subtype == "max_label" else "lowest"
        q = f'In the chart, which category has the {word} value of "{col_name}"?\n{PHRASE_INST}'
        return q, ranked[0], "text"

    if subtype == "second_label":
        ranked = sorted(labels, key=vals.get, reverse=True)
        if len(ranked) < 3:
            return None
        if (vals[ranked[0]] - vals[ranked[1]]) <= 0.025 * max(1.0, abs(vals[ranked[0]])):
            return None
        if (vals[ranked[1]] - vals[ranked[2]]) <= 0.025 * max(1.0, abs(vals[ranked[1]])):
            return None
        ans_lbl = ranked[1]
        q_stem = f'In the chart, which category has the second highest value of "{col_name}"?'
        if fmt == "letter" and len(labels) >= 4:
            q, L = gc._mc(rng, q_stem, ans_lbl, [l for l in labels if l != ans_lbl])
            return q, L, "letter"
        if fmt == "letter":
            return None
        return f"{q_stem}\n{PHRASE_INST}", ans_lbl, "text"

    if subtype == "bar_diff":
        pairs = [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:] if abs(vals[a] - vals[b]) > 1e-4]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        raw_v = abs(vals[a] - vals[b])
        ans = _fmt_num(raw_v)
        q_stem = f'In the chart, what is the absolute difference between the value of "{col_name}" for "{a}" and for "{b}"?'
        if fmt == "letter":
            dists = _float_distractors(rng, raw_v)
            if len(dists) < 3:
                return None
            q, L = gc._mc(rng, q_stem, ans, dists)
            return q, L, "letter"
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    if subtype == "bar_range":
        hi, lo = max(vals.values()), min(vals.values())
        if hi - lo <= 1e-4:
            return None
        ans = _fmt_num(hi - lo)
        q_stem = f'In the chart, what is the range (highest value minus lowest value) of "{col_name}"?'
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    if subtype == "bar_mean":
        if not (3 <= len(labels) <= 8):
            return None
        raw_v = sum(vals.values()) / len(labels)
        ans = _fmt_num(raw_v)
        q_stem = f'In the chart, what is the average value of "{col_name}" across all {len(labels)} categories?'
        if fmt == "letter":
            dists = _float_distractors(rng, raw_v)
            if len(dists) < 3:
                return None
            q, L = gc._mc(rng, q_stem, ans, dists)
            return q, L, "letter"
        inst = _num_inst_for(ans, fmt, v4_mode)
        return f"{q_stem}\n{inst}", ans, fmt

    if subtype == "count_above":
        # Pick an anchor label that is neither max nor tied within 3% of another bar
        cands = []
        for x in labels:
            vx = vals[x]
            if vx == max(vals.values()):
                continue
            if any(y != x and abs(vals[y] - vx) <= 0.03 * max(1.0, abs(vx)) for y in labels):
                continue
            cands.append(x)
        if not cands:
            return None
        x = rng.choice(cands)
        cnt = sum(1 for y in labels if vals[y] > vals[x])
        q_stem = f'In the chart, how many categories have a value of "{col_name}" strictly greater than "{x}"?'
        if fmt == "letter":
            q, L = gc._mc(rng, q_stem, cnt, gc._int_distractors(rng, cnt, lo=0))
            return q, L, "letter"
        return f"{q_stem}\n{NUMBER_INST}", str(cnt), "number"

    if subtype == "claim_verify":
        want_yes = rng.random() < 0.5
        avg_v = sum(vals.values()) / len(labels)
        above = [l for l in labels if vals[l] > avg_v * 1.08 + 0.5]
        below = [l for l in labels if vals[l] < avg_v * 0.92 - 0.5]
        if above and below:
            chosen = rng.choice(above if want_yes else below)
            q = (f'According to the chart, is the value of "{col_name}" for "{chosen}" strictly greater than '
                 f'the average of "{col_name}" across all shown categories?\n{YESNO_INST}')
            return q, ("yes" if want_yes else "no"), "yesno"
        pairs = [(a, b) for a in labels for b in labels if a != b and abs(vals[a] - vals[b]) > 0.08 * max(1.0, abs(vals[a]))]
        if not pairs:
            return None
        a, b = rng.choice(pairs)
        if (vals[a] > vals[b]) != want_yes:
            a, b = b, a
        q = f'According to the chart, is the value of "{col_name}" for "{a}" strictly greater than for "{b}"?\n{YESNO_INST}'
        return q, ("yes" if want_yes else "no"), "yesno"

    return None


def _box_overlap(a: list[float], b: list[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _box_area(b: list[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def compile_openimages_scenes(
    oi_img_dir: Path,
    oi_facts_dir: Path,
    ocr_facts_dir: Path,
    vocab: list[str],
    excluded_paths: set[str],
    seed: int = 20261216,
) -> tuple[list[dict], list[dict]]:
    """Compile verified multi-modal scene records across 1024x768 OpenImages v3 (textvqa_train, zero QA labels)."""
    from src import natural_evidence as ev

    rtdetr_map, depth_map, owl_map, ocr_map = {}, {}, {}, {}
    for p in sorted((oi_facts_dir / "rtdetr" / "textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); rtdetr_map[d["image_id"]] = d["facts"]
    for p in sorted((oi_facts_dir / "depth" / "textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); depth_map[d["image_id"]] = d["nearness"]
    for p in sorted((oi_facts_dir / "owl" / "textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); owl_map[d["image_id"]] = d
    if ocr_facts_dir.is_dir():
        for p in sorted(ocr_facts_dir.glob("part_*.jsonl")):
            for ln in p.read_text().splitlines():
                d = json.loads(ln); ocr_map[d["image_id"]] = d["lines"]

    common_ids = sorted(set(rtdetr_map) & set(depth_map) & set(owl_map))

    # Build empirical object co-occurrence across OpenImages scenes for hard negatives
    cooc: dict[str, Counter] = defaultdict(Counter)
    for iid in common_ids:
        cats = {f["label"] for f in rtdetr_map[iid] if f["score"] >= 0.85}
        for a in cats:
            for b in cats:
                if a != b:
                    cooc[a][b] += 1

    records = []
    for iid in common_ids:
        img_p = oi_img_dir / f"{iid}.jpg"
        if not img_p.is_file():
            img_p = oi_img_dir / f"{iid}.png"
        if not img_p.is_file():
            continue
        rp = str(img_p.resolve())
        if rp in excluded_paths:
            continue

        det = [f for f in rtdetr_map[iid] if f["score"] >= 0.85]
        owl = owl_map[iid]
        near = depth_map[iid]
        owl_max = owl.get("max_score", {})
        owl_counts = Counter(b["label"] for b in owl.get("boxes", []) if b["score"] >= 0.30)
        n_det = Counter(f["label"] for f in det)

        present_cats = sorted(n_det.keys())
        absent_clean = [c for c in vocab if n_det[c] == 0 and owl_max.get(c, 1.0) < 0.04]
        if not present_cats and not absent_clean:
            continue

        # 1. Easy exists vs Hard small-object / co-occurrence absent
        big_yes = [f["label"] for f in det if _box_area(f["box"]) >= 0.12]
        small_yes = [f["label"] for f in det if 0.004 <= _box_area(f["box"]) <= 0.065 and owl_counts[f["label"]] >= 1]
        scored_abs = sorted(
            [(max((cooc[p].get(c, 0) for p in present_cats), default=0), c) for c in absent_clean],
            reverse=True,
        )
        hard_no = [c for sc, c in scored_abs[:4] if sc >= 3]
        easy_no = [c for sc, c in scored_abs[-6:] if sc == 0] or absent_clean[-3:]

        # 2. Relative depth pairs (ratio >= 1.30, non-overlapping, dual-detector count agreement)
        depth_pairs = []
        valid_depth_cats = [
            c for c in present_cats
            if n_det[c] == owl_counts[c] and all(near.get(f["id"], 0.0) > 0 for f in det if f["label"] == c)
        ]
        for i, a in enumerate(valid_depth_cats):
            for b in valid_depth_cats[i + 1:]:
                a_boxes = [f for f in det if f["label"] == a]
                b_boxes = [f for f in det if f["label"] == b]
                if any(_box_overlap(x["box"], y["box"]) for x in a_boxes for y in b_boxes):
                    continue
                min_a = min(near[x["id"]] for x in a_boxes)
                max_a = max(near[x["id"]] for x in a_boxes)
                min_b = min(near[y["id"]] for y in b_boxes)
                max_b = max(near[y["id"]] for y in b_boxes)
                if min_a >= 1.25 * max_b:
                    depth_pairs.append((a, b))  # a is strictly closer than b
                elif min_b >= 1.25 * max_a:
                    depth_pairs.append((b, a))  # b is strictly closer than a

        # 3. 2D Spatial relations (unique single-instance objects in both detectors, strict margin 0.03)
        spatial_rels = []
        single_cats = [c for c in present_cats if n_det[c] == 1 and owl_counts[c] == 1]
        for i, a in enumerate(single_cats):
            ba = next(f["box"] for f in det if f["label"] == a)
            for b in single_cats[i + 1:]:
                bb = next(f["box"] for f in det if f["label"] == b)
                if _box_overlap(ba, bb):
                    continue
                if ba[2] + 0.03 < bb[0]:
                    spatial_rels.append((a, "to the left of", b, "to the right of"))
                elif bb[2] + 0.03 < ba[0]:
                    spatial_rels.append((a, "to the right of", b, "to the left of"))
                if ba[3] + 0.03 < bb[1]:
                    spatial_rels.append((a, "above", b, "below"))
                elif bb[3] + 0.03 < ba[1]:
                    spatial_rels.append((a, "below", b, "above"))

        # 4. Multi-instance exact counts (k in 2..6, dual-detector agreement)
        multi_counts = []
        for c in present_cats:
            if 2 <= n_det[c] <= 6 and owl_counts[c] == n_det[c]:
                supp = ev.count_certificates(ev.CountQuery(c), det, vocab, threshold=0.85, margin=0.01, max_detections=300)
                if supp and int(next(iter(supp))) == n_det[c]:
                    multi_counts.append((c, n_det[c]))

        # 5. Clean in-image spatial sign/label pairs (4-way MC using ONLY in-image text distractors -> zero OCR spelling drift!)
        sign_pairs = []
        raw_lines = ocr_map.get(iid, [])
        clean_lines = []
        for l in raw_lines:
            txt = " ".join(str(l.get("text", "")).split())
            if CLEAN_SIGN_RE.fullmatch(txt) and sum(ch.isalnum() for ch in txt) >= 2 and "%" not in txt:
                q_box = l.get("quad") or l.get("box")
                if q_box and len(q_box) == 8:
                    xs, ys = q_box[0::2], q_box[1::2]
                    bx = [min(xs), min(ys), max(xs), max(ys)]
                elif q_box and len(q_box) == 4:
                    bx = list(q_box)
                else:
                    continue
                if (bx[2] - bx[0]) >= 0.015 and (bx[3] - bx[1]) >= 0.012:
                    clean_lines.append((txt, bx))
        txt_counts = Counter(t.lower() for t, _ in clean_lines)
        uniq_lines = [(t, b) for t, b in clean_lines if txt_counts[t.lower()] == 1]
        if len(uniq_lines) >= 4:
            all_uniq_txts = [t for t, _ in uniq_lines]
            for anchor, a in uniq_lines:
                for dir_name, pred in (
                    ("directly above", lambda b: b[3] + 0.008 < a[1] and (a[1] - b[3]) < 0.18 and b[0] < a[2] and a[0] < b[2]),
                    ("directly below", lambda b: a[3] + 0.008 < b[1] and (b[1] - a[3]) < 0.18 and b[0] < a[2] and a[0] < b[2]),
                    ("directly to the left of", lambda b: b[2] + 0.008 < a[0] and (a[0] - b[2]) < 0.22 and b[1] < a[3] and a[1] < b[3]),
                    ("directly to the right of", lambda b: a[2] + 0.008 < b[0] and (b[0] - a[2]) < 0.22 and b[1] < a[3] and a[1] < b[3]),
                ):
                    hits = [t for t, b in uniq_lines if t != anchor and pred(b)]
                    if len(hits) == 1:
                        target_txt = hits[0]
                        in_img_dist = [t for t in all_uniq_txts if t not in (anchor, target_txt)]
                        if len(in_img_dist) >= 3:
                            sign_pairs.append((anchor, dir_name, target_txt, in_img_dist[:6]))

        # Keep scenes that support at least one non-trivial perception query
        if not (depth_pairs or spatial_rels or multi_counts or sign_pairs or (small_yes and hard_no)):
            continue

        records.append(dict(
            image_id=iid,
            image_path=rp,
            present_cats=present_cats,
            absent_clean=absent_clean[:8],
            big_yes=sorted(set(big_yes)),
            easy_no=easy_no[:4],
            small_yes=sorted(set(small_yes)),
            hard_no=hard_no,
            depth_pairs=depth_pairs[:8],
            spatial_rels=spatial_rels[:8],
            multi_counts=multi_counts[:6],
            sign_pairs=sign_pairs[:8],
        ))

    rng = random.Random(seed + 17)
    records.sort(key=lambda x: x["image_id"])
    rng.shuffle(records)
    probe_all = [r for i, r in enumerate(records) if i % 6 == 0]
    probe_all.sort(
        key=lambda r: (
            bool(r["depth_pairs"]) + bool(r["multi_counts"]) + bool(r["spatial_rels"]) + bool(r["sign_pairs"]),
            len(r["depth_pairs"]) + len(r["multi_counts"]) + len(r["spatial_rels"]) + len(r["sign_pairs"]),
        ),
        reverse=True,
    )
    probe_cands = probe_all[:1000]
    rest = [r for i, r in enumerate(records) if i % 6 != 0]
    rest.sort(
        key=lambda r: (
            bool(r["depth_pairs"]) + bool(r["spatial_rels"]) + bool(r["multi_counts"]) + bool(r["sign_pairs"]),
            len(r["depth_pairs"]) + len(r["spatial_rels"]) + len(r["multi_counts"]) + len(r["sign_pairs"]),
        ),
        reverse=True,
    )
    top_rest = rest[:3200]
    rng.shuffle(top_rest)
    return top_rest, probe_cands


def instantiate_openimages(rng: random.Random, rec: dict, subtype: str, diff: str, fmt: str, vocab: list[str], v4_mode: bool = False):
    """Verify & instantiate a grounded perception query on a 1024x768 OpenImages scene; returns (q, ans, fmt) or None."""
    def _maybe_rw_mc(q_mc: str) -> str:
        if v4_mode and rng.random() < 0.50 and q_mc.endswith(LETTER_INST):
            return q_mc[:-len(LETTER_INST)] + REALWORLD_LETTER_INST
        return q_mc

    if subtype == "easy_exists":
        want_yes = rng.random() < 0.5
        pool = rec["big_yes"] if want_yes else rec["easy_no"]
        if not pool:
            return None
        c = rng.choice(pool)
        inst = PHRASE_INST if v4_mode else YESNO_INST
        return f"Is there a {c} in the image?\n{inst}", ("yes" if want_yes else "no"), "yesno"

    if subtype == "hard_cooc_neg":
        want_yes = rng.random() < 0.5
        pool = (rec["small_yes"] or rec["present_cats"]) if want_yes else rec["hard_no"]
        if not pool:
            return None
        c = rng.choice(pool)
        inst = PHRASE_INST if v4_mode else YESNO_INST
        return f"Carefully inspect the entire scene. Is there a {c} visible in the image?\n{inst}", ("yes" if want_yes else "no"), "yesno"

    if subtype == "obj_ident":
        obj_cands = []
        sign_cands = []
        for closer, farther in rec.get("depth_pairs", []):
            if " " not in closer and " " not in farther:
                pair = [closer, farther]
                rng.shuffle(pair)
                q_s = f'Between the {pair[0]} and the {pair[1]} in the image, which object is closer to the camera?\n{PHRASE_INST}'
                obj_cands.append((q_s, closer))
        for a, true_rel, b, _ in rec.get("spatial_rels", []):
            if " " not in a and " " not in b:
                pair = [a, b]
                rng.shuffle(pair)
                q_s = f'Between the {pair[0]} and the {pair[1]} visible in the image, which object is {true_rel} the other?\n{PHRASE_INST}'
                obj_cands.append((q_s, a))
        for anchor, dir_name, target_txt, _ in rec.get("sign_pairs", []):
            if " " not in target_txt and target_txt.isalpha() and len(target_txt) >= 3:
                q_s = f'What single word is written {dir_name} "{anchor}" in the image?\n{PHRASE_INST}'
                sign_cands.append((q_s, target_txt))
        if obj_cands and (not sign_cands or rng.random() < 0.85):
            q_out, ans_out = rng.choice(obj_cands)
            return q_out, ans_out, "text"
        if sign_cands:
            q_out, ans_out = rng.choice(sign_cands)
            return q_out, ans_out, "text"
        return None

    if subtype == "multi_obj_sum":
        mc_list = list(rec.get("multi_counts", []))
        if len(mc_list) >= 2:
            (c1, k1), (c2, k2) = rng.sample(mc_list, 2)
            tot = int(k1) + int(k2)
        elif len(mc_list) == 1 and rec.get("spatial_rels"):
            c1, k1 = mc_list[0]
            singles = sorted({x for a, _, b, _ in rec["spatial_rels"] for x in (a, b) if x != c1})
            if not singles:
                return None
            c2 = rng.choice(singles)
            tot = int(k1) + 1
        else:
            return None
        q_stem = f'In the image, what is the total combined number of "{c1}" instances and "{c2}" instances?'
        if fmt == "letter":
            q, L = gc._mc(rng, q_stem, tot, gc._int_distractors(rng, tot, lo=2))
            return _maybe_rw_mc(q), L, "letter"
        return f"{q_stem}\n{NUMBER_INST}", str(tot), "number"

    if subtype == "rel_depth":
        if not rec["depth_pairs"]:
            return None
        closer, farther = rng.choice(rec["depth_pairs"])
        if fmt == "yesno":
            want_yes = rng.random() < 0.5
            a, b = (closer, farther) if want_yes else (farther, closer)
            q = f'In the scene, is every visible "{a}" closer to the camera than every visible "{b}"?\n{YESNO_INST}'
            return q, ("yes" if want_yes else "no"), "yesno"
        # 4-way MC: closer vs farther + 2 verified absent distractors (so only one present object is closer!)
        dist_abs = [c for c in rec["absent_clean"] if c not in (closer, farther)]
        if len(dist_abs) < 2:
            dist_abs = [c for c in vocab if c not in rec["present_cats"] and c not in (closer, farther)][:4]
        q_stem = f'Between "{closer}" and "{farther}", which object category is closer to the camera?'
        q, L = gc._mc(rng, q_stem, closer, [farther] + rng.sample(dist_abs, 2))
        return _maybe_rw_mc(q), L, "letter"

    if subtype == "spatial_rel":
        if not rec["spatial_rels"]:
            return None
        a, true_rel, b, opp_rel = rng.choice(rec["spatial_rels"])
        if fmt == "yesno":
            want_yes = rng.random() < 0.5
            rel = true_rel if want_yes else opp_rel
            q = f'In the image, is the "{a}" located {rel} the "{b}"?\n{YESNO_INST}'
            return q, ("yes" if want_yes else "no"), "yesno"
        dirs = ["to the left of", "to the right of", "above", "below"]
        q_stem = f'In the image, where is the "{a}" positioned relative to the "{b}"?'
        q, L = gc._mc(rng, q_stem, true_rel, [d for d in dirs if d != true_rel])
        return _maybe_rw_mc(q), L, "letter"

    if subtype == "multi_count":
        if not rec["multi_counts"]:
            return None
        c, k = rng.choice(rec["multi_counts"])
        if fmt == "yesno":
            want_yes = rng.random() < 0.5
            asked = k if want_yes else max(1, k + rng.choice((-2, -1, 1, 2)))
            if not want_yes and asked == k:
                asked = k + 1
            q = f'Count every visible instance carefully. Are there exactly {asked} "{c}" instances in the image?\n{YESNO_INST}'
            return q, ("yes" if want_yes else "no"), "yesno"
        q_stem = f'How many "{c}" instances are visible in the image?'
        if fmt == "letter":
            q, L = gc._mc(rng, q_stem, k, gc._int_distractors(rng, k, lo=1))
            return _maybe_rw_mc(q), L, "letter"
        return f"{q_stem}\n{NUMBER_INST}", str(k), "number"

    if subtype == "scene_sign_mc":
        if not rec["sign_pairs"]:
            return None
        anchor, dir_name, target_txt, in_img_dist = rng.choice(rec["sign_pairs"])
        if fmt == "yesno":
            want_yes = rng.random() < 0.5
            cand = target_txt if want_yes else rng.choice(in_img_dist)
            q = f'In the image, does the text written {dir_name} "{anchor}" read "{cand}"?\n{YESNO_INST}'
            return q, ("yes" if want_yes else "no"), "yesno"
        q_stem = f'In the image, which text is written {dir_name} "{anchor}"?'
        q, L = gc._mc(rng, q_stem, target_txt, in_img_dist)
        return _maybe_rw_mc(q), L, "letter"

    return None


# ---------------------------------------------------------------------------
# Benchmark Overlap Exclusion & Pre-Registered Probe V3 Builder
# ---------------------------------------------------------------------------
def load_excluded_paths(project_root: Path) -> set[str]:
    excluded = set()
    oa_dir = project_root / "runs/overlap_audit_20261117"
    for fn in ("top3.txt", "next12.txt"):
        f = oa_dir / fn
        if f.is_file():
            for ln in f.read_text().splitlines():
                parts = ln.split()
                if len(parts) >= 2:
                    excluded.add(str(Path(parts[1]).resolve()))
    nd = oa_dir / "near_duplicates_pixel_check.json"
    if nd.is_file():
        for r in json.loads(nd.read_text()):
            if float(r.get("frac_diff40", 1.0)) < 0.15 or float(r.get("corr", 0.0)) >= 0.96:
                excluded.add(str(Path(r["train"]).resolve()))
    oa = oa_dir / "overlap_audit.json"
    if oa.is_file():
        d = json.loads(oa.read_text())
        for s in d.get("sets", {}).values():
            for k in ("exact_file", "exact_rgb", "coco_id"):
                for p in s.get(k, []):
                    excluded.add(str(Path(p).resolve()))
    bl_v3 = project_root / "runs/v3_20261216/benchmark_overlap_blacklist.json"
    if bl_v3.is_file():
        for p in json.loads(bl_v3.read_text()):
            excluded.add(str(Path(p).resolve()))
    return excluded


def build_v3_universe(out_dir: Path, oi_facts_dir: Path, seed: int = 20261216):
    """Compile v3_universe pools + pixel-disjoint HeldoutProbe V3 (full & zero_tool) before any training."""
    from src.curriculum_bank import rgb_identity
    from src.verified_train import sha

    out_dir.mkdir(parents=True, exist_ok=True)
    proj_lumi = Path(os.environ.get("GLC_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
    data_root = Path(os.environ.get("GLC_DATA_ROOT", proj_lumi / "data"))
    vocab = json.loads((proj_lumi / "runs/natural_conjunction_scale_20260922_001/bank.json").read_text())["vocabulary"]
    excluded = load_excluded_paths(proj_lumi)

    print(f"[BuildV3] Compiling real_chart & OpenImages 1024x768 pools...", flush=True)
    chart_train, chart_probe_pool = compile_real_charts(
        data_root / "chartqa_train",
        data_root / "facts/chart/chartqa_train",
        excluded,
        seed=seed,
    )
    print(f"[BuildV3] real_chart compiled: train={len(chart_train)}, probe_cands={len(chart_probe_pool)}", flush=True)
    oi_train, oi_probe_pool = compile_openimages_scenes(
        data_root / "textvqa_train",
        oi_facts_dir,
        data_root / "facts/ocr/textvqa_train",
        vocab,
        excluded,
        seed=seed,
    )
    print(f"[BuildV3] openimages compiled: train={len(oi_train)}, probe_cands={len(oi_probe_pool)}", flush=True)

    # Enforce strict RGB pixel disjointness between train pools and probe pools in parallel (GIL-releasing C threads, zero fork deadlock)
    from concurrent.futures import ThreadPoolExecutor as _TPE
    all_real_recs = chart_train + oi_train + chart_probe_pool + oi_probe_pool
    uniq_paths = sorted({r["image_path"] for r in all_real_recs})
    print(f"[BuildV3] Computing RGB pixel digests across {len(uniq_paths)} unique real images (32 threads)...", flush=True)
    with _TPE(max_workers=32) as ex:
        sigs = list(ex.map(rgb_identity, [Path(p) for p in uniq_paths]))
    sig_map = {p: (tuple(sz), dg) for p, (sz, dg) in zip(uniq_paths, sigs)}
    print(f"[BuildV3] RGB pixel digests complete.", flush=True)

    train_rgb = set()
    clean_chart_train, clean_oi_train = [], []
    for r in chart_train:
        train_rgb.add(sig_map[r["image_path"]])
        clean_chart_train.append(r)
    for r in oi_train:
        train_rgb.add(sig_map[r["image_path"]])
        clean_oi_train.append(r)

    chart_probe_pool = [r for r in chart_probe_pool if sig_map[r["image_path"]] not in train_rgb]
    oi_probe_pool = [r for r in oi_probe_pool if sig_map[r["image_path"]] not in train_rgb]

    rng = random.Random(seed + 99)
    ws = gc.load_words()

    # Build 320-item HeldoutProbe V3 Full (80 per domain across the 4 frontier domains, 1 image per probe item)
    probe_img_dir = out_dir / "probe_images"
    probe_img_dir.mkdir(parents=True, exist_ok=True)

    probe_full = []
    used_probe_paths = set()
    used_probe_rgb = set()

    # 1) 80 real_chart frontier items (16 x 5 frontier subtypes)
    chart_targets = [
        ("second_label", "hard", "text", 16),
        ("bar_diff", "hard", "chart_num_text", 16),
        ("bar_mean", "hard", "chart_num_text", 16),
        ("count_above", "hard", "number", 16),
        ("claim_verify", "hard", "yesno", 16),
    ]
    for sub, diff, fmt, target_n in chart_targets:
        got = 0
        for rec in chart_probe_pool:
            if rec["image_path"] in used_probe_paths:
                continue
            sig_t = sig_map[rec["image_path"]]
            if sig_t in used_probe_rgb:
                continue
            inst = instantiate_real_chart(rng, rec, sub, diff, fmt)
            if inst is None:
                continue
            q, ans, actual_fmt = inst
            used_probe_paths.add(rec["image_path"])
            used_probe_rgb.add(sig_t)
            probe_full.append(dict(
                qid=f"pr_v3_chart_{sub}:{got:03d}",
                kind="v3_all",
                family="real_chart",
                subtype=sub,
                image_path=rec["image_path"],
                question=q,
                answer_type=actual_fmt,
                answers=[ans],
            ))
            got += 1
            if got >= target_n:
                break
        assert got == target_n, f"Short on chart probe {sub}: {got}/{target_n}"

    # 2) 80 openimages_scene frontier items (allocate rarest relational/depth/count specs first!)
    oi_targets = [
        ("rel_depth", "hard", "letter", 16),
        ("multi_count", "hard", "number", 16),
        ("spatial_rel", "hard", "letter", 16),
        ("scene_sign_mc", "hard", "letter", 16),
        ("hard_cooc_neg", "hard", "yesno", 16),
    ]
    for sub, diff, fmt, target_n in oi_targets:
        got = 0
        for rec in oi_probe_pool:
            if rec["image_path"] in used_probe_paths:
                continue
            sig_t = sig_map[rec["image_path"]]
            if sig_t in used_probe_rgb:
                continue
            inst = instantiate_openimages(rng, rec, sub, diff, fmt, vocab)
            if inst is None:
                continue
            q, ans, actual_fmt = inst
            used_probe_paths.add(rec["image_path"])
            used_probe_rgb.add(sig_t)
            probe_full.append(dict(
                qid=f"pr_v3_oi_{sub}:{got:03d}",
                kind="v3_all",
                family="openimages_scene",
                subtype=sub,
                image_path=rec["image_path"],
                question=q,
                answer_type=actual_fmt,
                answers=[ans],
            ))
            got += 1
            if got >= target_n:
                break
        assert got == target_n, f"Short on OpenImages probe {sub}: {got}/{target_n}"

    # 3) 80 sci_diagram_geom frontier items
    sci_targets = [
        ("bottleneck_remove", "hard", "yesno", 10),
        ("path_count", "hard", "number", 10),
        ("hop_reach", "hard", "letter", 10),
        ("piecewise_plot_math", "hard", "number", 10),
        ("composite_area", "hard", "number", 10),
        ("triangle_angles", "hard", "number", 10),
        ("coord_triangle", "hard", "number", 10),
        ("spatial_conj_count", "hard", "number", 10),
    ]
    p_idx = 0
    sci_probe_rows = []
    for sub, diff, fmt, target_n in sci_targets:
        got = 0
        while got < target_n:
            im, q, ans, _ = generate_programmatic_v3(rng, ws, "sci_diagram_geom", sub, diff, fmt)
            fn = probe_img_dir / f"P_SCI_{p_idx:04d}.png"
            p_idx += 1
            im.save(fn)
            sig = rgb_identity(fn)
            key_rgb = (tuple(sig[0]), sig[1])
            if key_rgb in used_probe_rgb or key_rgb in train_rgb:
                fn.unlink()
                continue
            used_probe_rgb.add(key_rgb)
            sci_probe_rows.append(dict(
                qid=f"pr_v3_sci_{sub}:{got:03d}",
                kind="v3_all",
                family="sci_diagram_geom",
                subtype=sub,
                image_path=str(fn.resolve()),
                question=q,
                answer_type=fmt,
                answers=[ans],
            ))
            got += 1
    probe_full.extend(sci_probe_rows)

    # 4) 80 visual_verify frontier items (strictly balanced yes/no)
    vv_targets = [
        ("table_bar_consistency", "hard", "yesno", 14),
        ("illusion_length", "hard", "yesno", 12),
        ("illusion_circle", "hard", "yesno", 12),
        ("illusion_parallel", "hard", "yesno", 12),
        ("chart_conflict", "hard", "yesno", 10),
        ("spot_diff_panels", "hard", "yesno", 10),
        ("stroop_count_verify", "hard", "number", 10),
    ]
    vv_probe_rows = []
    for sub, diff, fmt, target_n in vv_targets:
        got = 0
        while got < target_n:
            im, q, ans, _ = generate_programmatic_v3(rng, ws, "visual_verify", sub, diff, fmt)
            if fmt == "yesno":
                want = "yes" if (got % 2 == 0) else "no"
                if ans != want:
                    continue
            fn = probe_img_dir / f"P_VV_{p_idx:04d}.png"
            p_idx += 1
            im.save(fn)
            sig = rgb_identity(fn)
            key_rgb = (tuple(sig[0]), sig[1])
            if key_rgb in used_probe_rgb or key_rgb in train_rgb:
                fn.unlink()
                continue
            used_probe_rgb.add(key_rgb)
            vv_probe_rows.append(dict(
                qid=f"pr_v3_vv_{sub}:{got:03d}",
                kind="v3_all",
                family="visual_verify",
                subtype=sub,
                image_path=str(fn.resolve()),
                question=q,
                answer_type=fmt,
                answers=[ans],
            ))
            got += 1
    probe_full.extend(vv_probe_rows)

    # Also build 80 prog_chart frontier items for the zero-tool probe (240 items = 80 prog_chart + 80 sci + 80 vv)
    pc_targets = [
        ("axis_arith", "hard", "chart_num_text", 20),
        ("chart_second", "hard", "text", 20),
        ("series_gap_max", "hard", "text", 20),
        ("series_total_diff", "hard", "chart_num_text", 20),
    ]
    pc_probe_rows = []
    for sub, diff, fmt, target_n in pc_targets:
        got = 0
        while got < target_n:
            im, q, ans, _ = generate_programmatic_v3(rng, ws, "prog_chart", sub, diff, fmt)
            fn = probe_img_dir / f"P_PC_{p_idx:04d}.png"
            p_idx += 1
            im.save(fn)
            sig = rgb_identity(fn)
            key_rgb = (tuple(sig[0]), sig[1])
            if key_rgb in used_probe_rgb or key_rgb in train_rgb:
                fn.unlink()
                continue
            used_probe_rgb.add(key_rgb)
            pc_probe_rows.append(dict(
                qid=f"pr_v3_pc_{sub}:{got:03d}",
                kind="v3_unsup_all",
                family="prog_chart",
                subtype=sub,
                image_path=str(fn.resolve()),
                question=q,
                answer_type=fmt,
                answers=[ans],
            ))
            got += 1

    probe_unsup = (
        pc_probe_rows
        + [dict(r, kind="v3_unsup_all") for r in sci_probe_rows]
        + [dict(r, kind="v3_unsup_all") for r in vv_probe_rows]
    )

    # Save pools & probe specifications
    pools_dir = out_dir / "pools"
    pools_dir.mkdir(parents=True, exist_ok=True)
    (pools_dir / "real_chart_train.json").write_text(json.dumps(clean_chart_train) + "\n")
    (pools_dir / "openimages_train.json").write_text(json.dumps(clean_oi_train) + "\n")
    (pools_dir / "vocab.json").write_text(json.dumps(vocab) + "\n")
    (pools_dir / "probe_rgb_blacklist.json").write_text(json.dumps([list(x[0]) + [x[1]] for x in sorted(used_probe_rgb)]) + "\n")

    pf_dir = out_dir / "probe_full"
    pf_dir.mkdir(parents=True, exist_ok=True)
    (pf_dir / "probe.json").write_text(json.dumps(probe_full, indent=1) + "\n")
    (pf_dir / "spec.json").write_text(json.dumps(dict(
        bank="probe.json",
        kind="v3_all",
        min_gain=0.08,
        max_cut_increase=0.05,
        per_family_min_headroom=0.15,
    ), indent=2) + "\n")

    pu_dir = out_dir / "probe_unsup"
    pu_dir.mkdir(parents=True, exist_ok=True)
    (pu_dir / "probe.json").write_text(json.dumps(probe_unsup, indent=1) + "\n")
    (pu_dir / "spec.json").write_text(json.dumps(dict(
        bank="probe.json",
        kind="v3_unsup_all",
        min_gain=0.08,
        max_cut_increase=0.05,
        per_family_min_headroom=0.15,
    ), indent=2) + "\n")

    receipt = dict(
        seed=seed,
        zero_coco=True,
        real_chart_train_images=len(clean_chart_train),
        real_chart_multi_series=sum(1 for r in clean_chart_train if r["is_multi"]),
        openimages_train_images=len(clean_oi_train),
        openimages_with_depth=sum(1 for r in clean_oi_train if r["depth_pairs"]),
        openimages_with_spatial=sum(1 for r in clean_oi_train if r["spatial_rels"]),
        openimages_with_multicount=sum(1 for r in clean_oi_train if r["multi_counts"]),
        openimages_with_signs=sum(1 for r in clean_oi_train if r["sign_pairs"]),
        probe_full_count=len(probe_full),
        probe_full_by_family=dict(Counter(r["family"] for r in probe_full)),
        probe_unsup_count=len(probe_unsup),
        probe_unsup_by_family=dict(Counter(r["family"] for r in probe_unsup)),
        probe_full_sha256=sha(pf_dir / "probe.json"),
        probe_full_spec_sha256=sha(pf_dir / "spec.json"),
        probe_unsup_sha256=sha(pu_dir / "probe.json"),
        probe_unsup_spec_sha256=sha(pu_dir / "spec.json"),
        code_sha256=sha(Path(__file__)),
    )
    (out_dir / "universe_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2), flush=True)


def self_check():
    rng = random.Random(20261216)
    ws = gc.load_words()
    cnt = 0
    for dom, sub, diffs, fmts in V3_SPECS_ZERO_TOOL:
        for d in diffs:
            for f in fmts:
                im, q, ans, _ = generate_programmatic_v3(rng, ws, dom, sub, d, f)
                assert isinstance(im, Image.Image) and im.size[0] >= 400 and im.size[1] >= 300, (dom, sub, im.size)
                assert isinstance(q, str) and len(q) > 20
                assert isinstance(ans, str) and len(ans) >= 1
                if f == "letter":
                    assert ans in ("A", "B", "C", "D")
                elif f == "yesno":
                    assert ans in ("yes", "no")
                elif f in ("number", "chart_num_text"):
                    float(ans)
                cnt += 1
    print(f"V3 SELF_CHECK PASS: {cnt} high-DPI programmatic specs verified cleanly.")


def build_oi_v4_pool(universe_dir: Path, oi_facts_dir: Path, seed: int = 20261217):
    """Build stratified 3,200-scene openimages_train_v4.json balancing depth, spatial, multi_count, and signs
    while strictly preserving zero overlap with benchmark images and frozen HeldoutProbe V3."""
    from concurrent.futures import ThreadPoolExecutor as _TPE
    from src.curriculum_bank import rgb_identity

    proj_lumi = Path(os.environ.get("GLC_PROJECT_ROOT", Path(__file__).resolve().parents[4]))
    data_root = Path(os.environ.get("GLC_DATA_ROOT", proj_lumi / "data"))
    pools_dir = universe_dir / "pools"
    vocab = json.loads((pools_dir / "vocab.json").read_text())
    probe_items = json.loads((universe_dir / "probe_full/probe.json").read_text())
    probe_paths = {str(Path(it["image_path"]).resolve()) for it in probe_items}
    probe_rgb = {((row[0], row[1]), row[2]) for row in json.loads((pools_dir / "probe_rgb_blacklist.json").read_text())}
    excluded = load_excluded_paths(proj_lumi) | probe_paths

    # Temporarily collect ALL non-probe candidate records by passing full rest pool
    ocr_dir = proj_lumi / "runs/natural_ocr_20260925_001/facts/ocr/textvqa_train"
    if not ocr_dir.is_dir():
        ocr_dir = data_root / "facts/ocr/textvqa_train"

    from src import natural_evidence as ev
    rtdetr_map, depth_map, owl_map, ocr_map = {}, {}, {}, {}
    for p in sorted((oi_facts_dir / "rtdetr/textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); rtdetr_map[d["image_id"]] = d["facts"]
    for p in sorted((oi_facts_dir / "depth/textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); depth_map[d["image_id"]] = d["nearness"]
    for p in sorted((oi_facts_dir / "owl/textvqa_train").glob("part_*.jsonl")):
        for ln in p.read_text().splitlines():
            d = json.loads(ln); owl_map[d["image_id"]] = d
    if ocr_dir.is_dir():
        for p in sorted(ocr_dir.glob("part_*.jsonl")):
            for ln in p.read_text().splitlines():
                d = json.loads(ln); ocr_map[d["image_id"]] = d["lines"]

    common_ids = sorted(set(rtdetr_map) & set(depth_map) & set(owl_map))
    cooc: dict[str, Counter] = defaultdict(Counter)
    for iid in common_ids:
        cats = {f["label"] for f in rtdetr_map[iid] if f["score"] >= 0.85}
        for a in cats:
            for b in cats:
                if a != b:
                    cooc[a][b] += 1

    oi_img_dir = data_root / "textvqa_train"
    all_recs = []
    for iid in common_ids:
        img_p = oi_img_dir / f"{iid}.jpg"
        if not img_p.is_file():
            img_p = oi_img_dir / f"{iid}.png"
        if not img_p.is_file():
            continue
        rp = str(img_p.resolve())
        if rp in excluded:
            continue
        det = [f for f in rtdetr_map[iid] if f["score"] >= 0.85]
        owl = owl_map[iid]
        near = depth_map[iid]
        owl_max = owl.get("max_score", {})
        owl_counts = Counter(b["label"] for b in owl.get("boxes", []) if b["score"] >= 0.30)
        n_det = Counter(f["label"] for f in det)
        present_cats = sorted(n_det.keys())
        absent_clean = [c for c in vocab if n_det[c] == 0 and owl_max.get(c, 1.0) < 0.04]
        if not present_cats and not absent_clean:
            continue
        big_yes = [f["label"] for f in det if _box_area(f["box"]) >= 0.12]
        small_yes = [f["label"] for f in det if 0.004 <= _box_area(f["box"]) <= 0.065 and owl_counts[f["label"]] >= 1]
        scored_abs = sorted(
            [(max((cooc[p].get(c, 0) for p in present_cats), default=0), c) for c in absent_clean],
            reverse=True,
        )
        hard_no = [c for sc, c in scored_abs[:4] if sc >= 3]
        easy_no = [c for sc, c in scored_abs[-6:] if sc == 0] or absent_clean[-3:]

        depth_pairs = []
        valid_depth_cats = [
            c for c in present_cats
            if n_det[c] == owl_counts[c] and all(near.get(f["id"], 0.0) > 0 for f in det if f["label"] == c)
        ]
        for i, a in enumerate(valid_depth_cats):
            for b in valid_depth_cats[i + 1:]:
                a_boxes = [f for f in det if f["label"] == a]
                b_boxes = [f for f in det if f["label"] == b]
                if any(_box_overlap(x["box"], y["box"]) for x in a_boxes for y in b_boxes):
                    continue
                min_a, max_a = min(near[x["id"]] for x in a_boxes), max(near[x["id"]] for x in a_boxes)
                min_b, max_b = min(near[y["id"]] for y in b_boxes), max(near[y["id"]] for y in b_boxes)
                if min_a >= 1.25 * max_b:
                    depth_pairs.append((a, b))
                elif min_b >= 1.25 * max_a:
                    depth_pairs.append((b, a))

        spatial_rels = []
        single_cats = [c for c in present_cats if n_det[c] == 1 and owl_counts[c] == 1]
        for i, a in enumerate(single_cats):
            ba = next(f["box"] for f in det if f["label"] == a)
            for b in single_cats[i + 1:]:
                bb = next(f["box"] for f in det if f["label"] == b)
                if _box_overlap(ba, bb):
                    continue
                if ba[2] + 0.03 < bb[0]:
                    spatial_rels.append((a, "to the left of", b, "to the right of"))
                elif bb[2] + 0.03 < ba[0]:
                    spatial_rels.append((a, "to the right of", b, "to the left of"))
                if ba[3] + 0.03 < bb[1]:
                    spatial_rels.append((a, "above", b, "below"))
                elif bb[3] + 0.03 < ba[1]:
                    spatial_rels.append((a, "below", b, "above"))

        multi_counts = []
        for c in present_cats:
            if 2 <= n_det[c] <= 6 and owl_counts[c] == n_det[c]:
                supp = ev.count_certificates(ev.CountQuery(c), det, vocab, threshold=0.85, margin=0.01, max_detections=300)
                if supp and int(next(iter(supp))) == n_det[c]:
                    multi_counts.append((c, n_det[c]))

        sign_pairs = []
        raw_lines = ocr_map.get(iid, [])
        clean_lines = []
        for l in raw_lines:
            txt = " ".join(str(l.get("text", "")).split())
            if CLEAN_SIGN_RE.fullmatch(txt) and sum(ch.isalnum() for ch in txt) >= 2 and "%" not in txt:
                q_box = l.get("quad") or l.get("box")
                if q_box and len(q_box) == 8:
                    xs, ys = q_box[0::2], q_box[1::2]
                    bx = [min(xs), min(ys), max(xs), max(ys)]
                elif q_box and len(q_box) == 4:
                    bx = list(q_box)
                else:
                    continue
                if (bx[2] - bx[0]) >= 0.015 and (bx[3] - bx[1]) >= 0.012:
                    clean_lines.append((txt, bx))
        txt_counts = Counter(t.lower() for t, _ in clean_lines)
        uniq_lines = [(t, b) for t, b in clean_lines if txt_counts[t.lower()] == 1]
        if len(uniq_lines) >= 4:
            all_uniq_txts = [t for t, _ in uniq_lines]
            for anchor, a in uniq_lines:
                for dir_name, pred in (
                    ("directly above", lambda b: b[3] + 0.008 < a[1] and (a[1] - b[3]) < 0.18 and b[0] < a[2] and a[0] < b[2]),
                    ("directly below", lambda b: a[3] + 0.008 < b[1] and (b[1] - a[3]) < 0.18 and b[0] < a[2] and a[0] < b[2]),
                    ("directly to the left of", lambda b: b[2] + 0.008 < a[0] and (a[0] - b[2]) < 0.22 and b[1] < a[3] and a[1] < b[3]),
                    ("directly to the right of", lambda b: a[2] + 0.008 < b[0] and (b[0] - a[2]) < 0.22 and b[1] < a[3] and a[1] < b[3]),
                ):
                    hits = [t for t, b in uniq_lines if t != anchor and pred(b)]
                    if len(hits) == 1:
                        target_txt = hits[0]
                        in_img_dist = [t for t in all_uniq_txts if t not in (anchor, target_txt)]
                        if len(in_img_dist) >= 3:
                            sign_pairs.append((anchor, dir_name, target_txt, in_img_dist[:6]))

        if not (depth_pairs or spatial_rels or multi_counts or sign_pairs or (small_yes and hard_no)):
            continue
        all_recs.append(dict(
            image_id=iid,
            image_path=rp,
            present_cats=present_cats,
            absent_clean=absent_clean[:8],
            big_yes=sorted(set(big_yes)),
            easy_no=easy_no[:4],
            small_yes=sorted(set(small_yes)),
            hard_no=hard_no,
            depth_pairs=depth_pairs[:8],
            spatial_rels=spatial_rels[:8],
            multi_counts=multi_counts[:6],
            sign_pairs=sign_pairs[:8],
        ))

    rng = random.Random(seed)
    all_recs.sort(key=lambda x: x["image_id"])
    rng.shuffle(all_recs)
    # Stratified round-robin selection across multi_counts, depth_pairs, spatial_rels, and sign_pairs
    buckets = [
        sorted([r for r in all_recs if r["multi_counts"]], key=lambda r: (len(r["multi_counts"]), bool(r["spatial_rels"]), bool(r["depth_pairs"])), reverse=True),
        sorted([r for r in all_recs if r["depth_pairs"]], key=lambda r: (len(r["depth_pairs"]), bool(r["spatial_rels"]), bool(r["multi_counts"])), reverse=True),
        sorted([r for r in all_recs if r["spatial_rels"]], key=lambda r: (len(r["spatial_rels"]), bool(r["depth_pairs"]), bool(r["multi_counts"])), reverse=True),
        sorted([r for r in all_recs if r["sign_pairs"]], key=lambda r: (bool(r["depth_pairs"]) + bool(r["spatial_rels"]) + bool(r["multi_counts"]), len(r["sign_pairs"])), reverse=True),
        all_recs,
    ]
    chosen = []
    seen_ids = set()
    ptrs = [0] * len(buckets)
    while len(chosen) < 3400 and any(ptrs[i] < len(buckets[i]) for i in range(len(buckets))):
        for b_i in range(len(buckets)):
            while ptrs[b_i] < len(buckets[b_i]) and buckets[b_i][ptrs[b_i]]["image_id"] in seen_ids:
                ptrs[b_i] += 1
            if ptrs[b_i] < len(buckets[b_i]):
                rec = buckets[b_i][ptrs[b_i]]
                ptrs[b_i] += 1
                seen_ids.add(rec["image_id"])
                chosen.append(rec)
                if len(chosen) >= 3400:
                    break

    with _TPE(max_workers=32) as ex:
        sigs = list(ex.map(rgb_identity, [Path(r["image_path"]) for r in chosen]))
    clean_v4 = [
        r for r, (sz, dg) in zip(chosen, sigs)
        if (tuple(sz), dg) not in probe_rgb and r["image_path"] not in probe_paths
    ][:3200]
    rng.shuffle(clean_v4)

    out_file = pools_dir / "openimages_train_v4.json"
    out_file.write_text(json.dumps(clean_v4) + "\n")
    summary = dict(
        total=len(clean_v4),
        with_depth=sum(bool(r["depth_pairs"]) for r in clean_v4),
        with_spatial=sum(bool(r["spatial_rels"]) for r in clean_v4),
        with_multicount=sum(bool(r["multi_counts"]) for r in clean_v4),
        with_signs=sum(bool(r["sign_pairs"]) for r in clean_v4),
        zero_probe_overlap=True,
    )
    (pools_dir / "openimages_v4_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self_check")
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--oi_facts", type=Path, required=True)
    b.add_argument("--seed", type=int, default=20261216)
    b4 = sub.add_parser("build_oi_v4")
    b4.add_argument("--universe_dir", type=Path, required=True)
    b4.add_argument("--oi_facts", type=Path, required=True)
    b4.add_argument("--seed", type=int, default=20261217)
    a = p.parse_args()
    if a.cmd == "self_check":
        self_check()
    elif a.cmd == "build":
        build_v3_universe(a.out, a.oi_facts, seed=a.seed)
    elif a.cmd == "build_oi_v4":
        build_oi_v4_pool(a.universe_dir, a.oi_facts, seed=a.seed)


if __name__ == "__main__":
    main()
