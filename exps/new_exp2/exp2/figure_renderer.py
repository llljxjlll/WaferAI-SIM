"""Paired base/W bars on a log axis, system speedup and ideal-overlap bound.

Forked from exps/exp2/exp2_1/plot_results.py::_paired_chart (layout, colors,
grouping and line styles kept) so short bars stay legible: bar values are
normalized to the figure maximum and drawn on a decade-aligned log axis.
"""
from __future__ import annotations

import html
import math
from pathlib import Path

# Plot box and bar placement measured from the reference figure (inner frame
# 883 x 236 px): pair centers at 30 + 152.1*model + 62*condition px, each
# bar 28 px wide, base and optimized touching.
REF_W,REF_H=883.0,236.0
REF_FIRST,REF_MODEL_STEP,REF_PAIR_STEP,REF_BAR=30.0,152.1,62.0,28.0
ONE_X_COLOR,ONE_X_WIDTH='#1C3C63',3.2
BOUND_WIDTH,BOUND_DOT_R=3.6,6
LEFT,RIGHT,TOP,BOTTOM=88,105,112,150
WIDTH=1600
PW=WIDTH-LEFT-RIGHT
PH=round(PW*REF_H/REF_W)
HEIGHT=TOP+PH+BOTTOM
HEADROOM_DECADES=0.12   # unlabeled space above the tallest bar
# Right-axis speedup per log decade; the smallest step that fits the data is
# used, so every right label sits exactly on a labeled decade gridline.
SPEED_STEPS=(0.25,0.5,0.75,1.0,1.5,2.0,2.5,5.0,10.0)


def _e(value):
    return html.escape(str(value))


def log_floor(values):
    """Decade at or below the smallest positive normalized value."""
    smallest=min(values)
    if not smallest>0:
        raise ValueError('log axis requires positive bar values')
    return 10.0**math.floor(math.log10(smallest)+1e-12)


def paired_chart(rows, output, *, title, subtitle, note, base_key, optimized_key,
                 bar_axis_label, optimized_label, base_color, optimized_color,
                 speed_key='system_speedup', bound_key='ideal_overlap_bound_speedup',
                 bound_label='ideal-overlap bound', speed_color='#C23B23',
                 bound_color='#4A4A4A', model_order=(), model_labels=None, expected_cases=12):
    if len(rows)!=expected_cases:
        raise ValueError(f'{Path(output).name}: expected {expected_cases} cases, got {len(rows)}')
    peak=max(float(r[k]) for r in rows for k in (base_key,optimized_key))
    normalized=[float(r[k])/peak for r in rows for k in (base_key,optimized_key)]
    floor=log_floor(normalized)
    low,high=math.log10(floor),HEADROOM_DECADES
    sy_bar=lambda v: TOP+PH*(1-(math.log10(v)-low)/(high-low))
    max_speed=max(1.1,max(float(r[k]) for r in rows for k in (speed_key,bound_key))*1.03)
    decades=round(-low)
    step=next(s for s in SPEED_STEPS if s*(high-low)>=max_speed)
    speed_top=step*(high-low)
    sy_speed=lambda v: TOP+PH*(1-v/speed_top)

    order={m:i for i,m in enumerate(model_order)}
    rows=sorted(rows,key=lambda r:(order[r['model_id']],r['length_tag']!='SS'))
    if [r['model_id'] for r in rows]!=[m for m in model_order for _ in (0,1)]:
        raise ValueError('each model needs exactly one SS and one LS case')
    scale=PW/REF_W
    centers=[LEFT+scale*(REF_FIRST+REF_MODEL_STEP*(i//2)+REF_PAIR_STEP*(i%2)) for i in range(len(rows))]
    bw=scale*REF_BAR

    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{WIDTH/2}" y="34" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">{_e(title)}</text>',
        f'<text x="{WIDTH/2}" y="58" text-anchor="middle" font-family="sans-serif" font-size="12" fill="#444">{_e(subtitle)}</text>',
        f'<text x="{WIDTH/2}" y="78" text-anchor="middle" font-family="sans-serif" font-size="11" fill="#8B1A1A">{_e(note)}</text>']
    # Log grid: labeled decades, light unlabeled 2x/5x minor lines.
    for decade in range(round(low),1):
        for mult in (1,2,5):
            v=mult*10.0**decade
            if v<floor-1e-15 or v>1+1e-12:
                continue
            y=sy_bar(v)
            if mult==1:
                parts+=[f'<line x1="{LEFT}" y1="{y:.2f}" x2="{WIDTH-RIGHT}" y2="{y:.2f}" stroke="#B5B5B5"/>',
                        f'<text x="{LEFT-8}" y="{y+4:.2f}" text-anchor="end" font-family="sans-serif" font-size="10">{v:g}</text>']
            else:
                parts.append(f'<line data-role="minor-grid" x1="{LEFT}" y1="{y:.2f}" x2="{WIDTH-RIGHT}" y2="{y:.2f}" stroke="#E2E2E2"/>')
    for tick in range(decades+1):
        v=step*tick
        parts.append(f'<text x="{WIDTH-RIGHT+8}" y="{sy_speed(v)+4:.2f}" font-family="sans-serif" font-size="10">{v:.2f}×</text>')
    y1=sy_speed(1.0)
    parts.append(f'<line data-role="one-x-line" x1="{LEFT}" y1="{y1:.2f}" x2="{WIDTH-RIGHT}" y2="{y1:.2f}" '
                 f'stroke="{ONE_X_COLOR}" stroke-width="{ONE_X_WIDTH}" stroke-dasharray="7,5"/>')
    bottom=TOP+PH
    for r,c in zip(rows,centers):
        for key,x,color,role in ((base_key,c-bw,base_color,'base-bar'),(optimized_key,c,optimized_color,'overlap-bar')):
            y=sy_bar(float(r[key])/peak)
            parts.append(f'<rect data-role="{role}" x="{x:.2f}" y="{y:.2f}" width="{bw:.2f}" height="{bottom-y:.2f}" '
                         f'fill="{color}" stroke="#222" stroke-width="3"/>')
        parts.append(f'<text x="{c:.2f}" y="{bottom+16}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#444">{_e(r["length_tag"])}</text>')
    for i,model in enumerate(model_order):
        c=(centers[2*i]+centers[2*i+1])/2
        for j,text in enumerate((model_labels or {}).get(model,(rows[2*i]['model'],))):
            parts.append(f'<text data-role="model-label" x="{c:.2f}" y="{bottom+38+17*j}" text-anchor="middle" '
                         f'font-family="sans-serif" font-size="15" font-weight="bold">{_e(text)}</text>')

    def line(key,color,width,dash,role,radius,fill,point_width):
        coords=' '.join(f'{x:.2f},{sy_speed(float(r[key])):.2f}' for x,r in zip(centers,rows))
        parts.append(f'<polyline data-role="{role}-line" points="{coords}" fill="none" stroke="{color}" '
                     f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash}/>')
        for x,r in zip(centers,rows):
            parts.append(f'<circle data-role="{role}-point" cx="{x:.2f}" cy="{sy_speed(float(r[key])):.2f}" '
                         f'r="{radius}" fill="{fill}" stroke="{color}" stroke-width="{point_width}"/>')
    line(speed_key,speed_color,10.125,'','system-speedup',13.02,'white',7.65)
    line(bound_key,bound_color,BOUND_WIDTH,' stroke-dasharray="7,4"','ideal-bound',BOUND_DOT_R,bound_color,1)

    ly=HEIGHT-24;sx=LEFT+190
    parts+=[f'<rect x="{LEFT}" y="{ly-13}" width="18" height="13" fill="{base_color}"/>',
        f'<text x="{LEFT+25}" y="{ly-2}" font-family="sans-serif" font-size="11">base</text>',
        f'<rect x="{LEFT+80}" y="{ly-13}" width="18" height="13" fill="{optimized_color}"/>',
        f'<text x="{LEFT+105}" y="{ly-2}" font-family="sans-serif" font-size="11">{_e(optimized_label)}</text>',
        f'<line x1="{sx}" y1="{ly-7}" x2="{sx+40}" y2="{ly-7}" stroke="{speed_color}" stroke-width="10.125" stroke-linecap="round"/>',
        f'<circle cx="{sx+20}" cy="{ly-7}" r="13.02" fill="white" stroke="{speed_color}" stroke-width="7.65"/>',
        f'<text x="{sx+50}" y="{ly-2}" font-family="sans-serif" font-size="11">system speedup</text>',
        f'<line x1="{sx+190}" y1="{ly-7}" x2="{sx+230}" y2="{ly-7}" stroke="{bound_color}" stroke-width="{BOUND_WIDTH}" stroke-dasharray="7,4"/>',
        f'<circle cx="{sx+210}" cy="{ly-7}" r="{BOUND_DOT_R}" fill="{bound_color}" stroke="{bound_color}" stroke-width="1"/>',
        f'<text x="{sx+240}" y="{ly-2}" font-family="sans-serif" font-size="11">{_e(bound_label)}</text>',
        f'<text x="21" y="{TOP+PH/2}" text-anchor="middle" font-family="sans-serif" font-size="12" '
        f'transform="rotate(-90 21 {TOP+PH/2})">{_e(bar_axis_label)}</text>',
        f'<text x="{WIDTH-18}" y="{TOP+PH/2}" text-anchor="middle" font-family="sans-serif" font-size="12" '
        f'transform="rotate(90 {WIDTH-18} {TOP+PH/2})">speedup</text>',
        f'<rect x="{LEFT}" y="{TOP}" width="{PW}" height="{PH}" fill="none" stroke="#222" stroke-width="1.2"/>',
        '</svg>']
    Path(output).parent.mkdir(parents=True,exist_ok=True)
    Path(output).write_text('\n'.join(parts)+'\n',encoding='utf-8')
    return dict(log_floor=floor,bar_peak=peak,speed_axis_max=speed_top,speed_step_per_decade=step)
