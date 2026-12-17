#!/usr/bin/env python3
"""Paired base/W bars (log axis), system speedup line and ideal-overlap bound."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from deployment_inputs import ROOT,LEGACY,sha256
from figure_renderer import paired_chart

FIGURE_MODEL_ORDER=('llama2_7b','gpt3_175b','llama3_8b','llama3_1_405b','mixtral_8x7b','deepseek_v3')
MODEL_LABELS={'llama2_7b':('LLaMA2','-7B'),'gpt3_175b':('GPT3','-175B'),'llama3_8b':('LLaMA3','-8B'),
              'llama3_1_405b':('LLaMA3.1','-405B'),'mixtral_8x7b':('Mixtral','-8×7B'),'deepseek_v3':('DeepSeek','V3')}
# One palette for all four figures: (base bar, optimized bar), system line/points, bound line/points.
BAR_COLORS=('#C0B3CD','#A7B6A1')
LINE_COLORS=dict(speed_color='#3E4F94',bound_color='#B22222')
BOUND_LABEL='ideal-overlap bound (max(compute, GEMM comm))'
THROUGHPUT_AXIS='normalized throughput (log)'
LATENCY_AXIS='normalized latency (log)'


def prefill_latency(row):
    """Same-instance prefill: latency of the instance batch, base and W."""
    point=row['same_instance_at_W_point']
    return {**row,'latency_base_s':point['T_base_s'],'latency_optimized_s':point['T_W_s']}


def plot(results=ROOT/'results',figures=ROOT/'figures'):
    results,figures=Path(results),Path(figures)
    figures.mkdir(parents=True,exist_ok=True)
    # name, title, bar keys, bar axis, what bars show, colors
    throughput=('performance_base','performance_optimized',THROUGHPUT_AXIS)
    specs=(
        ('training_e2e','Training: independently optimized base/W deployments',throughput,
         'valid training tokens/s',BAR_COLORS),
        ('inference_request_e2e','Inference E2E throughput: prefill + full decode + KV transfer',throughput,
         'generated tokens/s',BAR_COLORS),
        ('inference_prefill_e2e','Prefill latency: base vs W on the same instance (mesh, batch)',
         ('latency_base_s','latency_optimized_s',LATENCY_AXIS),
         'prefill instance latency (lower is better)',BAR_COLORS),
        ('inference_decode_e2e','Decode capacity component of joint PD deployment',throughput,
         'decode request capacity',BAR_COLORS),
    )
    inputs=json.loads((results/'resolved_inputs.json').read_text())
    settings=inputs['experiment']
    tp_label=' TP>=2;' if all(settings[k].get('min_tp_degree',1)>=2 and settings[k].get('min_expert_tp_degree',1)>=2 for k in ('training','serving')) else ''
    records=[]
    for name,title,(base_key,optimized_key,axis),bars,(base_color,opt_color) in specs:
        rows=json.loads((results/(name+'.json')).read_text())
        if name=='inference_prefill_e2e':
            rows=[prefill_latency(r) for r in rows]
        for row in rows:
            if row['ideal_overlap_bound_speedup']<row['system_speedup']-1e-12:
                raise ValueError('ideal-overlap bound below system speedup')
            if abs(row['system_speedup']-row['performance_optimized']/row['performance_base'])>1e-12:
                raise ValueError('system speedup must equal optimized performance / baseline performance')
            if axis==LATENCY_AXIS and abs(row['system_speedup']-row[base_key]/row[optimized_key])>1e-12:
                raise ValueError('prefill speedup must equal baseline latency / optimized latency')
        destination=figures/(name+'.svg')
        scale=paired_chart(rows,destination,title=title,
            subtitle=(f'Bars: {bars}, normalized to the figure maximum, log scale (left). '
                      'Lines (right): system speedup (solid); ideal-overlap upper bound on the searched W partition (dashed).'),
            note=f'H1024 resource replay;{tp_label} config_base* vs config_W*. No model-uncertainty bands.',
            base_key=base_key,optimized_key=optimized_key,bar_axis_label=axis,optimized_label='optimized',
            base_color=base_color,optimized_color=opt_color,bound_label=BOUND_LABEL,
            model_order=FIGURE_MODEL_ORDER,model_labels=MODEL_LABELS,
            **LINE_COLORS)
        records.append(dict(figure=str(destination),source_sha256=sha256(results/(name+'.json')),
            bar_metric=('prefill instance latency s (same mesh/batch)' if axis==LATENCY_AXIS else rows[0]['performance_unit']),
            bar_scale='log10, normalized to figure maximum',bar_log_floor=scale['log_floor'],
            line_metric='system_speedup',bound_metric='ideal_overlap_bound_speedup'))
    metadata=dict(schema_version='new_exp2.e2e_figures.v2',figures=records,
        renderer_sha256=sha256(ROOT/'figure_renderer.py'),
        forked_from=str(LEGACY/'plot_results.py'),
        system_speedup='optimized throughput / baseline throughput (prefill: baseline latency / optimized latency on the same instance)',
        inference_main_metric='joint PD complete generated tokens/s; P, full D and KV bottlenecks included',
        simulation_invoked=False)
    (results/'plot_data.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=ROOT/'results')
    p.add_argument('--figures',type=Path,default=ROOT/'figures')
    a=p.parse_args();plot(a.results,a.figures)
    print('generated 4 SVG figures (training and joint inference are primary)')
