#!/usr/bin/env python3
"""Plot optimized throughput, two baselines, and ideal-overlap attainment."""

from __future__ import annotations

import argparse
import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COLORS = {
    "LLaMA-2-7B": "#24557a", "GPT-3-175B": "#28735a",
    "LLaMA-3-8B": "#633c8e", "LLaMA-3.1-405B": "#a65300",
    "Mixtral-8x7B-single-expert": "#a65300",
    "DeepSeek-V3-single-routed-expert": "#633c8e",
    "Mixtral-8x7B": "#633c8e", "DeepSeek-V3": "#a65300",
}
MODEL_SHORT = {
    "LLaMA-2-7B": "L2-7B", "GPT-3-175B": "GPT3-175B",
    "LLaMA-3-8B": "L3-8B", "LLaMA-3.1-405B": "L3.1-405B",
    "Mixtral-8x7B-single-expert": "Mixtral", "DeepSeek-V3-single-routed-expert": "DeepSeek",
    "Mixtral-8x7B": "Mixtral", "DeepSeek-V3": "DeepSeek",
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def svg_chart(rows: list[dict[str, str]], title: str, subtitle: str,
              width: int, height: int) -> str:
    left, right, top, bottom = 95, width - 112, 128, height - 176
    pw, ph = right - left, bottom - top
    maximum = max(float(row[field]) for row in rows for field in (
        "optimized_tflops", "no_overlap_tflops", "grid_epsilon_tflops"))
    axis_max = maximum * 1.12 if maximum else 1.0
    slot = pw / len(rows)
    bar_width = min(34, slot * 0.55)

    def perf_y(value: float) -> float:
        return bottom - ph * value / axis_max

    def fraction_y(value: float) -> float:
        return bottom - ph * min(1.0, max(0.0, value))

    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2:.1f}" y="32" text-anchor="middle" font-family="sans-serif" font-size="21" font-weight="bold">{escape(title)}</text>',
        f'<text x="{width/2:.1f}" y="55" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#555">{escape(subtitle)}</text>',
        f'<text x="{width/2:.1f}" y="73" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#666">Bar = optimized; blue = serial phases; orange = fixed grid + ε; line = max(compute phase, communication phase) / optimized time</text>',
    ]
    for index in range(6):
        fraction = index / 5
        y = bottom - fraction * ph
        items.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#d0d0d0" stroke-width="1"/>',
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{axis_max*fraction:.1f}</text>',
            f'<text x="{right+9}" y="{y+4:.2f}" font-family="sans-serif" font-size="11">{fraction:.0%}</text>',
        ])
    points = []
    current_group = None
    group_start = 0
    for index, row in enumerate(rows):
        cx = left + (index + 0.5) * slot
        optimized = float(row["optimized_tflops"])
        serial = float(row["no_overlap_tflops"])
        epsilon = float(row["grid_epsilon_tflops"])
        fraction = float(row["ideal_overlap_attainment"])
        y = perf_y(optimized)
        color = COLORS.get(row["model"], "#24557a")
        items.append(
            f'<rect data-role="optimized-bar" data-case="{escape(row["case_id"])}" '
            f'x="{cx-bar_width/2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
            f'height="{bottom-y:.2f}" fill="{color}" stroke="#111" stroke-width="0.8">'
            f'<title>{escape(row["case_id"])}; Sigma={escape(row["sigma_comp"])}/'
            f'{escape(row["sigma_comm"])}; '
            f'{escape(row.get("optimized_communication_streams", row.get("communication_streams", "")))}</title></rect>'
        )
        # Horizontal offsets keep coincident baseline values inspectable.
        sy = perf_y(serial)
        ey = perf_y(epsilon)
        items.append(
            f'<circle data-role="no-overlap-point" cx="{cx-4:.2f}" cy="{sy:.2f}" r="4.8" '
            'fill="#1776b6" stroke="white" stroke-width="1.2"/>'
        )
        diamond = f"{cx+4:.2f},{ey-5:.2f} {cx+9:.2f},{ey:.2f} {cx+4:.2f},{ey+5:.2f} {cx-1:.2f},{ey:.2f}"
        items.append(f'<polygon data-role="grid-epsilon-point" points="{diamond}" fill="#dc6b21" stroke="white" stroke-width="1.2"/>')
        points.append(f"{cx:.2f},{fraction_y(fraction):.2f}")
        label = "S=" + row["seq_len"]
        items.append(f'<text x="{cx:.2f}" y="{bottom+20}" text-anchor="middle" font-family="sans-serif" font-size="9.5">{escape(label)}</text>')
        if row["family"] == "exp1_1":
            short_ops = {"all_gather": "AG", "reduce_scatter": "RS", "all_reduce": "AR"}
            collective_label = "+".join(short_ops.get(op, op) for op in
                                        row["optimized_collectives"].split("+"))
            items.append(
                f'<text data-role="selected-collectives" x="{cx:.2f}" y="{bottom+34}" '
                f'text-anchor="middle" font-family="sans-serif" font-size="8" fill="#555">'
                f'{escape(collective_label)}</text>')
        group = MODEL_SHORT.get(row["model"], row["model"])
        if row["family"] == "exp1_1":
            group += "/" + ("Attn" if row["layer"] == "attention" else "MLP")
        else:
            group += "/" + row["placement"]
        if current_group is None:
            current_group, group_start = group, index
        if group != current_group:
            midpoint = left + (group_start + index) * slot / 2
            items.append(f'<text x="{midpoint:.2f}" y="{bottom+53}" text-anchor="middle" font-family="sans-serif" font-size="10">{escape(current_group)}</text>')
            current_group, group_start = group, index
    midpoint = left + (group_start + len(rows)) * slot / 2
    items.append(f'<text x="{midpoint:.2f}" y="{bottom+53}" text-anchor="middle" font-family="sans-serif" font-size="10">{escape(current_group or "")}</text>')
    joined_points = " ".join(points)
    items.append(f'<polyline data-role="ideal-overlap-attainment-line" points="{joined_points}" fill="none" stroke="#36a65d" stroke-width="2.3"/>')
    for point in points:
        x, y = point.split(",")
        items.append(f'<circle cx="{x}" cy="{y}" r="2.5" fill="#36a65d"/>')
    legend_y = height - 77
    items.extend([
        f'<rect x="{left+12}" y="{legend_y-10}" width="14" height="14" fill="#633c8e" stroke="#111"/>',
        f'<text x="{left+32}" y="{legend_y+2}" font-family="sans-serif" font-size="11">Optimized TFLOP/s</text>',
        f'<circle cx="{left+220}" cy="{legend_y-3}" r="5" fill="#1776b6"/>',
        f'<text x="{left+233}" y="{legend_y+2}" font-family="sans-serif" font-size="11">Serial phases</text>',
        f'<polygon points="{left+345},{legend_y-9} {left+351},{legend_y-3} {left+345},{legend_y+3} {left+339},{legend_y-3}" fill="#dc6b21"/>',
        f'<text x="{left+360}" y="{legend_y+2}" font-family="sans-serif" font-size="11">Grid + ε</text>',
        f'<line x1="{left+470}" y1="{legend_y-3}" x2="{left+496}" y2="{legend_y-3}" stroke="#36a65d" stroke-width="2.3"/>',
        f'<text x="{left+502}" y="{legend_y+2}" font-family="sans-serif" font-size="11">Ideal overlap ratio</text>',
        f'<text x="{left}" y="{height-28}" font-family="sans-serif" font-size="10" fill="#666">Left: logical TFLOP/s · Right: max(isolated compute, isolated communication) / optimized time · HBM excluded.</text>',
        '</svg>',
    ])
    return "\n".join(items) + "\n"

DENSE_MODEL_ORDER = (
    "LLaMA-2-7B", "GPT-3-175B", "LLaMA-3-8B", "LLaMA-3.1-405B",
    "Mixtral-8x7B-single-expert", "DeepSeek-V3-single-routed-expert",
)
DENSE_MODEL_LABELS = {
    "LLaMA-2-7B": "MHA-S / LLaMA-2-7B", "GPT-3-175B": "MHA-L / GPT-3-175B",
    "LLaMA-3-8B": "GQA-S / LLaMA-3-8B", "LLaMA-3.1-405B": "GQA-L / LLaMA-3.1-405B",
    "Mixtral-8x7B-single-expert": "MoE-S / Mixtral",
    "DeepSeek-V3-single-routed-expert": "MoE-L / DeepSeek-V3",
}
DENSE_LAYERS = (("attention", "Attn"), ("mlp", "MLP"))
SEQ_LIGHT = ("#9ecae1", "#a8dcc8")   # same light bar colours as exp1/exp1_1 dual_axis
LINE_COLOR = "#a23b72"
SEQ_DARK = ("#24557a", "#28735a")    # dark partners of SEQ_LIGHT (exp1/exp1_1 dual_axis naive baseline)


def svg_dense_defs() -> str:
    """Baseline hatches in each S's dark colour on a transparent ground (the light bar shows through).

    serial = 45° stripes, grid+eps = 45° cross-hatch.
    """
    out = ["<defs>"]
    for si, c in enumerate(SEQ_DARK):
        out.append(
            f'<pattern id="hatch-serial-{si}" width="6" height="6" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="2.4" height="6" fill="{c}"/></pattern>')
        out.append(
            f'<pattern id="hatch-eps-{si}" width="7" height="7" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><rect width="1.6" height="7" fill="{c}"/>'
            f'<rect width="7" height="1.6" fill="{c}"/></pattern>')
    out.append("</defs>")
    return "".join(out)


def svg_dense_chart(rows: list[dict[str, str]], mesh: str, operator: str) -> str:
    """exp1-1 chart: per-layer-group normalised bars in the dual_axis style."""
    width = 1500
    left, right, top, bottom = 92, 100, 82, 218
    pw = width - left - right
    ph = round(pw * 175 / 647)          # plot-frame aspect ratio 647:175
    height = top + ph + bottom
    y_top = 1.1                          # frame top; leaves head-room above 1.0
    by_key = {(r["layer"], r["model"], int(r["seq_len"])): r for r in rows}
    items_: list[tuple[float, dict[str, str], str, int]] = []
    model_spans, layer_spans, group_max = [], [], {}
    cursor = 0.0
    for li, (layer, layer_label) in enumerate(DENSE_LAYERS):
        models = [m for m in DENSE_MODEL_ORDER if any(k[:2] == (layer, m) for k in by_key)]
        start = None
        for mi, model in enumerate(models):
            seqs = sorted(k[2] for k in by_key if k[:2] == (layer, model))
            m_start = cursor
            for si, seq in enumerate(seqs):
                items_.append((cursor, by_key[(layer, model, seq)], layer, si))
                start = cursor if start is None else start
                cursor += 1.0
            model_spans.append((DENSE_MODEL_LABELS[model], m_start, cursor - 1.0))
            if mi != len(models) - 1:
                cursor += 0.65
        layer_spans.append((layer, layer_label, start, cursor - 1.0))
        if li != len(DENSE_LAYERS) - 1:
            cursor += 0.9
    for layer, _ in DENSE_LAYERS:
        group_max[layer] = max(float(r[f]) for _, r, ly, _ in items_ if ly == layer
                               for f in ("optimized_tflops", "no_overlap_tflops",
                                         "grid_epsilon_tflops"))
    x_min, x_max = -0.65, items_[-1][0] + 0.65
    sx = lambda x: left + (x - x_min) / (x_max - x_min) * pw
    sy = lambda v: top + ph * (1.0 - min(y_top, max(0.0, v)) / y_top)
    bar_scale = pw / (x_max - x_min)
    bar_width = 0.74 * bar_scale
    seq_values = sorted({int(r["seq_len"]) for _, r, _, _ in items_})
    esc = escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_dense_defs(),
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="21">'
        f'{esc(mesh)} — {"First GEMM" if operator == "GEMM_FIRST" else "Second GEMM"}</text>',
        f'<text x="{width/2}" y="56" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#555">'
        'bars and baseline fills are normalized by the highest value in each group (Attn / MLP): '
        + "; ".join(f'{lbl} max = {group_max[ly]:.1f} TFLOP/s' for ly, lbl in DENSE_LAYERS)
        + '; line = ideal-overlap attainment</text>',
    ]
    for tick in range(6):
        v = tick / 5
        y = sy(v)
        parts += [
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#b8b8b8" stroke-width="1.15"/>',
            f'<text x="{left-10}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{v:.1f}</text>',
            f'<text x="{width-right+10}" y="{y+4:.2f}" font-family="sans-serif" font-size="11">{v:.0%}</text>',
        ]
    for x_unit, r, layer, si in items_:
        x = sx(x_unit)
        gmax = group_max[layer]
        opt = float(r["optimized_tflops"]) / gmax
        ser = float(r["no_overlap_tflops"]) / gmax
        eps = float(r["grid_epsilon_tflops"]) / gmax
        y = sy(opt)
        parts.append(
            f'<rect data-role="optimized-bar" data-case="{esc(r["case_id"])}" '
            f'x="{x-bar_width/2:.2f}" y="{y:.2f}" width="{bar_width:.2f}" height="{top+ph-y:.2f}" '
            f'fill="{SEQ_LIGHT[si % 2]}">'
            f'<title>{esc(r["case_id"])}: optimized {float(r["optimized_tflops"]):.1f}, '
            f'serial {float(r["no_overlap_tflops"]):.1f}, grid+eps {float(r["grid_epsilon_tflops"]):.1f} TFLOP/s; '
            f'attainment {float(r["ideal_overlap_attainment"]):.1%}</title></rect>')
        parts.append(
            f'<text x="{x:.2f}" y="{top+ph+18}" text-anchor="middle" font-family="sans-serif" font-size="9.5">S={r["seq_len"]}</text>')
        short_ops = {"all_gather": "AG", "reduce_scatter": "RS", "all_reduce": "AR"}
        coll = "+".join(short_ops.get(op, op) for op in r["optimized_collectives"].split("+"))
        parts.append(
            f'<text data-role="selected-collectives" x="{x:.2f}" y="{top+ph+31}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="8" fill="#555">{esc(coll)}</text>')
        # Baselines fill the bar from the bottom: serial on the left half, grid+eps on the right half.
        half, bx, base = bar_width / 2, x - bar_width / 2, top + ph
        for role, val, pat, x0 in (("no-overlap-fill", ser, "serial", bx),
                                   ("grid-epsilon-fill", eps, "eps", x)):
            yb = sy(val)
            parts += [
                f'<rect data-role="{role}" x="{x0:.2f}" y="{yb:.2f}" width="{half:.2f}" height="{base-yb:.2f}" '
                f'fill="url(#hatch-{pat}-{si % 2})"/>',
                f'<line x1="{x0:.2f}" y1="{yb:.2f}" x2="{x0+half:.2f}" y2="{yb:.2f}" '
                f'stroke="{SEQ_DARK[si % 2]}" stroke-width="2"/>']
        parts += [
            f'<line x1="{x:.2f}" y1="{min(sy(ser), sy(eps)):.2f}" x2="{x:.2f}" y2="{base:.2f}" '
            f'stroke="{SEQ_DARK[si % 2]}" stroke-width="0.8"/>',
            f'<rect data-role="bar-outline" x="{bx:.2f}" y="{y:.2f}" width="{bar_width:.2f}" '
            f'height="{base-y:.2f}" fill="none" stroke="#000" stroke-width="1.2"/>']
    for layer, _ in DENSE_LAYERS:
        pts = [(sx(x_), sy(float(r["ideal_overlap_attainment"])))
               for x_, r, ly, _ in items_ if ly == layer]
        parts.append(
            f'<polyline data-layer="{layer}" data-role="ideal-overlap-attainment-line" '
            f'points="{" ".join(f"{a:.2f},{b:.2f}" for a, b in pts)}" fill="none" stroke="{LINE_COLOR}" '
            'stroke-width="6.75" stroke-linejoin="round" stroke-linecap="round"/>')
        for a, b in pts:
            parts.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="8.68" fill="white" stroke="{LINE_COLOR}" stroke-width="5.1"/>')
    parts.append(f'<rect data-role="plot-frame" x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" stroke="#111" stroke-width="1.5"/>')
    for label, a, b in model_spans:
        s0, s1 = sx(a - 0.42), sx(b + 0.42)
        c = (s0 + s1) / 2
        y = top + ph + 46
        family, name = label.split(" / ", 1)
        parts += [
            f'<line x1="{s0:.2f}" y1="{y:.2f}" x2="{s1:.2f}" y2="{y:.2f}" stroke="#666" stroke-width="1.1"/>',
            f'<text x="{c:.2f}" y="{y+14:.2f}" text-anchor="middle" font-family="sans-serif" font-size="9.5">'
            f'<tspan x="{c:.2f}">{esc(family)}</tspan><tspan x="{c:.2f}" dy="12">{esc(name)}</tspan></text>']
    for layer, label, a, b in layer_spans:
        s0, s1 = sx(a - 0.52), sx(b + 0.52)
        c = (s0 + s1) / 2
        y = top + ph + 91
        parts += [
            f'<line x1="{s0:.2f}" y1="{y:.2f}" x2="{s1:.2f}" y2="{y:.2f}" stroke="#333" stroke-width="2"/>',
            f'<text x="{c:.2f}" y="{y+21:.2f}" text-anchor="middle" font-family="sans-serif" font-size="14" font-weight="bold">{label}</text>']
    ly_ = height - 45
    parts += [
        f'<text x="22" y="{top+ph/2}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(-90 22 {top+ph/2})">Normalized performance (per-group max = 1)</text>',
        f'<text x="{width-20}" y="{top+ph/2}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(90 {width-20} {top+ph/2})">Ideal-overlap attainment</text>',
    ]
    lx = left
    for si, seq in enumerate(seq_values[:2]):
        parts += [
            f'<rect x="{lx}" y="{ly_}" width="18" height="13" fill="{SEQ_LIGHT[si]}" stroke="#000" stroke-width="1.2"/>',
            f'<text x="{lx+24}" y="{ly_+11}" font-family="sans-serif" font-size="11">Optimized, S={seq}</text>']
        lx += 175
    parts += [
        f'<rect x="{lx}" y="{ly_}" width="18" height="13" fill="url(#hatch-serial-0)" stroke="#000" stroke-width="0.8"/>',
        f'<rect x="{lx+20}" y="{ly_}" width="18" height="13" fill="url(#hatch-serial-1)" stroke="#000" stroke-width="0.8"/>',
        f'<text x="{lx+44}" y="{ly_+11}" font-family="sans-serif" font-size="11">Serial phases (left half)</text>',
        f'<rect x="{lx+210}" y="{ly_}" width="18" height="13" fill="url(#hatch-eps-0)" stroke="#000" stroke-width="0.8"/>',
        f'<rect x="{lx+230}" y="{ly_}" width="18" height="13" fill="url(#hatch-eps-1)" stroke="#000" stroke-width="0.8"/>',
        f'<text x="{lx+254}" y="{ly_+11}" font-family="sans-serif" font-size="11">Grid + ε (right half)</text>',
        f'<line x1="{lx+400}" y1="{ly_+7}" x2="{lx+440}" y2="{ly_+7}" stroke="{LINE_COLOR}" stroke-width="6.75"/>',
        f'<circle cx="{lx+420}" cy="{ly_+7}" r="8.68" fill="white" stroke="{LINE_COLOR}" stroke-width="5.1"/>',
        f'<text x="{lx+452}" y="{ly_+11}" font-family="sans-serif" font-size="11">Ideal-overlap attainment</text>',
        f'<rect data-role="figure-frame" x="1" y="1" width="{width-2}" height="{height-2}" fill="none" stroke="#111" stroke-width="1.4"/>',
        '</svg>']
    return "\n".join(parts) + "\n"

MOE_SEQ_LIGHT = ("#B99AD3", "#E7A74F")   # purple = short seq, yellow = long seq
MOE_LINE = "#007F86"
MOE_PLACEMENTS = (("compact", "Compact / adjacent"), ("noncompact", "Non-compact / corners"))


def svg_moe_defs() -> str:
    """Hatch patterns: serial = diagonal stripes, grid+eps = cross-hatch, in the seq-length colour."""
    out = ["<defs>"]
    for m, c in enumerate(MOE_SEQ_LIGHT):
        out.append(f'<pattern id="hatch-serial-{m}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
                   f'<rect width="6" height="6" fill="white"/><rect width="3" height="6" fill="{c}"/></pattern>')
        out.append(f'<pattern id="hatch-eps-{m}" width="6" height="6" patternUnits="userSpaceOnUse">'
                   f'<rect width="6" height="6" fill="white"/><rect width="3" height="6" fill="{c}"/><rect width="6" height="3" fill="{c}"/></pattern>')
    out.append("</defs>")
    return "".join(out)


def svg_moe_chart(rows: list[dict[str, str]], title: str, subtitle: str) -> str:
    """exp1-2 chart: per-model-group normalised light bars, enlarged baselines."""
    # plot frame aspect ratio 420:233 (width:height), as requested
    left, right, top = 82, 886, 130.45
    bottom = top + (right - left) * 233 / 420
    dy = bottom - 515.0                  # shift of everything below the frame
    width, height = 980, round(720 + dy)
    ph = bottom - top
    models = [m for m in ("Mixtral-8x7B", "DeepSeek-V3") if any(r["model"] == m for r in rows)]
    gmax = {m: max(float(r[f]) for r in rows if r["model"] == m
                   for f in ("optimized_tflops", "no_overlap_tflops", "grid_epsilon_tflops"))
            for m in models}
    seq_values = sorted({int(r["seq_len"]) for r in rows})
    seq_idx = lambda r: 0 if int(r["seq_len"]) == seq_values[0] else 1   # 0 = short, 1 = long
    y_top = 1.1   # frame top; head-room above 1.0
    sy = lambda v: bottom - ph * min(y_top, max(0.0, v)) / y_top
    panel_w = (right - left) / 2
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_moe_defs(),
        f'<text x="{width/2}" y="31" text-anchor="middle" font-family="sans-serif" font-size="21" font-weight="bold">{escape(title)}</text>',
        f'<text x="{width/2}" y="55" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#444">{escape(subtitle)}</text>',
        f'<text x="{width/2}" y="73" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#666">'
        'normalized by the highest value in each model group: '
        + "; ".join(f'{MODEL_SHORT[m]} max = {gmax[m]:.1f} TFLOP/s' for m in models) + '</text>',
    ]
    for i in range(6):
        v = i / 5
        y = sy(v)
        parts += [
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="#c5c5c5" stroke-width="1"/>',
            f'<text x="{left-9}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="11">{v:.1f}</text>',
            f'<text x="{right+9}" y="{y+4:.2f}" font-family="sans-serif" font-size="11">{v:.0%}</text>']
    markers, lines = [], []
    for pi, (placement, plabel) in enumerate(MOE_PLACEMENTS):
        x0 = left + pi * panel_w
        sub = [r for r in rows if r["placement"] == placement]
        sub.sort(key=lambda r: (models.index(r["model"]), int(r["seq_len"])))
        slot = panel_w / max(len(sub), 1)
        pts = []
        for i, r in enumerate(sub):
            cx = x0 + (i + 0.5) * slot
            g = gmax[r["model"]]
            opt, ser, eps = (float(r[k]) / g for k in
                             ("optimized_tflops", "no_overlap_tflops", "grid_epsilon_tflops"))
            bw, gap = 26.0, 2.0
            si = seq_idx(r)
            base = MOE_SEQ_LIGHT[si]
            tip = (f'{escape(r["case_id"])}: optimized {float(r["optimized_tflops"]):.1f}, serial '
                   f'{float(r["no_overlap_tflops"]):.1f}, grid+eps {float(r["grid_epsilon_tflops"]):.1f} TFLOP/s; '
                   f'attainment {float(r["ideal_overlap_attainment"]):.1%}; Sigma={escape(r["sigma_comp"])}/{escape(r["sigma_comm"])}')
            for j, (role, val, fill) in enumerate((
                    ("no-overlap-bar", ser, f"url(#hatch-serial-{si})"),
                    ("grid-epsilon-bar", eps, f"url(#hatch-eps-{si})"),
                    ("optimized-bar", opt, base))):
                bx = cx + (j - 1) * (bw + gap) - bw / 2
                y = sy(val)
                parts.append(
                    f'<rect data-role="{role}" data-case="{escape(r["case_id"])}" x="{bx:.2f}" y="{y:.2f}" '
                    f'width="{bw:.2f}" height="{bottom-y:.2f}" fill="{fill}" stroke="#111" stroke-width="0.8">'
                    f'<title>{tip}</title></rect>')
            parts.append(f'<text x="{cx:.2f}" y="{bottom+18:.2f}" text-anchor="middle" font-family="sans-serif" font-size="10">S={r["seq_len"]}</text>')
            pts.append((cx, sy(float(r["ideal_overlap_attainment"]))))
        lines.append(
            f'<polyline data-placement="{placement}" points="{" ".join(f"{a:.2f},{b:.2f}" for a, b in pts)}" fill="none" '
            f'stroke="{MOE_LINE}" stroke-width="10.125" stroke-linejoin="round" stroke-linecap="round"/>')
        lines += [f'<circle cx="{a:.2f}" cy="{b:.2f}" r="12.375" fill="white" stroke="{MOE_LINE}" stroke-width="6.75"/>' for a, b in pts]
        for mi, m in enumerate(models):
            idx = [i for i, r in enumerate(sub) if r["model"] == m]
            if idx:
                parts.append(f'<text x="{x0 + (idx[0] + idx[-1] + 1) * slot / 2:.2f}" y="{bottom+70:.2f}" text-anchor="middle" font-family="sans-serif" font-size="12">{MODEL_SHORT[m]}</text>')
        parts.append(f'<text x="{x0 + panel_w/2:.2f}" y="{bottom+100:.2f}" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="bold">{plabel}</text>')
    parts += markers + lines
    parts += [
        f'<rect x="{left}" y="{top}" width="{right-left}" height="{ph}" fill="none" stroke="#111" stroke-width="1.2"/>',
        f'<text x="22" y="{(top+bottom)/2}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(-90 22 {(top+bottom)/2})">Normalized performance</text>',
        f'<text x="{width-18}" y="{(top+bottom)/2}" text-anchor="middle" font-family="sans-serif" font-size="13" transform="rotate(90 {width-18} {(top+bottom)/2})">Ideal-overlap attainment</text>',
    ]
    ly = bottom + 160
    parts += [
        f'<rect x="82" y="{ly-6}" width="18" height="12" fill="url(#hatch-serial-0)" stroke="#111" stroke-width="0.8"/>',
        f'<text x="106" y="{ly+4}" font-family="sans-serif" font-size="11">Serial phases</text>',
        f'<rect x="200" y="{ly-6}" width="18" height="12" fill="url(#hatch-eps-0)" stroke="#111" stroke-width="0.8"/>',
        f'<text x="224" y="{ly+4}" font-family="sans-serif" font-size="11">Grid + ε</text>',
        f'<rect x="300" y="{ly-6}" width="18" height="12" fill="{MOE_SEQ_LIGHT[0]}" stroke="#111" stroke-width="0.8"/>',
        f'<rect x="324" y="{ly-6}" width="18" height="12" fill="{MOE_SEQ_LIGHT[1]}" stroke="#111" stroke-width="0.8"/>',
        f'<text x="348" y="{ly+4}" font-family="sans-serif" font-size="11">Optimized: short S={seq_values[0]} / long S={seq_values[-1]}</text>',
        f'<line x1="620" y1="{ly}" x2="660" y2="{ly}" stroke="{MOE_LINE}" stroke-width="10.125"/>',
        f'<circle cx="640" cy="{ly}" r="12.375" fill="white" stroke="{MOE_LINE}" stroke-width="6.75"/>',
        f'<text x="672" y="{ly+4}" font-family="sans-serif" font-size="11">Ideal-overlap attainment</text>',
        '</svg>']
    return "\n".join(parts) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    rows = read_rows(args.input)
    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = (("exp1_1", row["mesh"], row["operator"]) if row["family"] == "exp1_1"
               else ("exp1_2", row["profile"], row["operator"]))
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        if key[0] == "exp1_1":
            family, mesh, operator = key
            path = args.output / family / f"{mesh}_{operator.lower()}_dual_axis.svg"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg_dense_chart(group, mesh, operator), encoding="utf-8")
            print(path)
            legacy = "ag_gemm" if operator == "GEMM_FIRST" else "gemm_rs"
            (args.output / family / f"{mesh}_{legacy}_dual_axis.svg").unlink(missing_ok=True)
            continue
        else:
            family, profile, operator = key
            path = args.output / family / profile.lower() / f"{operator.lower()}.svg"
            width, height = 980, 720
            title = f"{operator.replace('_', ' ').title()} · {profile}"
            subtitle = "Exp1-2 routed-expert MoE · nine EP groups with 6x6 routes and transit-die NoC contention"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(svg_moe_chart(group, title, subtitle), encoding="utf-8")
        print(path)
        if key[0] == "exp1_1":
            # Retire generated names that incorrectly prescribe a collective.
            legacy = "ag_gemm" if operator == "GEMM_FIRST" else "gemm_rs"
            (args.output / family / f"{mesh}_{legacy}_dual_axis.svg").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
