"""Descriptive GEMM-only means, matched by logical operator rather than placement.

A config kernel's T_* already includes multiplicity. Do not multiply it again.
Independent batch choices are compared as GEMM FLOP/s; equal shapes reduce to
T_base/T_W. Non-GEMM work and EP dispatch/combine composites never enter here.
"""
from __future__ import annotations

from collections import defaultdict
import math


def gemm_nodes(config, phase=None):
    mode=config['mode'];time_key=('same_schedule_T_base_s' if config.get('_controlled') else 'T_base_s') if mode=='base' else 'T_W_s'
    phase=phase or config['scenario']['phase']
    # Every GEMM service time is the concurrent time on the whole stage
    # instance (dense TP, or all EP x expert-TP groups), so per-die rates use
    # the instance die count.
    dies=math.prod(config['parallelism']['logical_instance_shape'])
    if dies<=0:
        raise ValueError('stage instance must contain at least one die')
    nodes=defaultdict(lambda:dict(time_s=0.0,valid_flops=0.0,matrix_count=0,recompute_matrices=0,source_shapes=set(),dies=dies))
    for stage in config['stages']:
        for layer in stage['global_sigma_assignment']:
            kernels=[(layer['layer_index'],k) for k in layer['GEMMs']]
            for index,k in kernels:
                _accumulate(nodes,(phase,index,k['name'],'fwd' if k['role']=='recompute_fwd' else k['role']),k,time_key)
        for k in stage['lm_head']:
            _accumulate(nodes,(phase,-1,k['name'],'fwd' if k['role']=='recompute_fwd' else k['role']),k,time_key)
    return dict(nodes)


def _accumulate(nodes,key,k,time_key):
    # Only the explicit GEMM list is consumed. A2A, norm, conversions,
    # optimizer and system-stage time are deliberately absent.
    if min(k['M'],k['N'],k['K'])<=0 or k['multiplicity']<=0:
        raise ValueError('GEMM dimensions and multiplicity must be positive')
    service=k.get(time_key,k['T_base_s'])
    if service<=0 or not math.isfinite(service):
        raise ValueError('GEMM service time must be finite and positive')
    n=nodes[key]
    n['time_s']+=service
    n['valid_flops']+=2*k['M']*k['N']*k['K']*k['multiplicity']
    n['matrix_count']+=k['multiplicity']
    if k['role']=='recompute_fwd':
        n['recompute_matrices']+=k['multiplicity']
    n['source_shapes'].add((k['M'],k['N'],k['K']))


def time_weighted_speedup(records):
    """Optimized-service-time-weighted mean of per-node FLOP/s ratios.

    Equals sum(T_base * W_work/base_work) / sum(T_W): the baseline time each
    node would need for the optimized work, over the optimized time. With equal
    work this is sum(T_base)/sum(T_W), the GEMM-only Amdahl aggregate.
    """
    optimized=sum(r['optimized_service_s'] for r in records)
    return sum(r['speedup']*r['optimized_service_s'] for r in records)/optimized


def time_weighted_per_die_speedup(records):
    """Same weighting, with each side's FLOP/s divided by its instance dies.

    Removes the gain from simply giving one replica a larger TP/EP mesh."""
    optimized=sum(r['optimized_service_s'] for r in records)
    return sum(r['per_die_speedup']*r['optimized_service_s'] for r in records)/optimized


def compare_gemms(base_configs, optimized_configs):
    """Unweighted arithmetic mean over matched logical GEMM nodes.

    Attention GEMMs, MLA, LM head, router matmul, dX and dW are included.
    Recompute executions belong to their logical forward node; extra work
    remains included in system time. Report unmatched nodes explicitly.
    """
    base={};optimized={}
    for c in base_configs:
        for key,value in gemm_nodes(c).items():
            if key in base: raise ValueError('duplicate baseline phase/layer/GEMM')
            base[key]=value
    for c in optimized_configs:
        for key,value in gemm_nodes(c).items():
            if key in optimized: raise ValueError('duplicate optimized phase/layer/GEMM')
            optimized[key]=value
    common=sorted(base.keys()&optimized.keys())
    if not common:
        raise ValueError('no shared logical GEMM operators')
    records=[]
    for key in common:
        b,w=base[key],optimized[key]
        ratio=(w['valid_flops']/w['time_s'])/(b['valid_flops']/b['time_s'])
        per_die=ratio*b['dies']/w['dies']
        records.append(dict(phase=key[0],layer_index=key[1],name=key[2],role=key[3],
            baseline_service_s=b['time_s'],optimized_service_s=w['time_s'],
            baseline_valid_flops=b['valid_flops'],optimized_valid_flops=w['valid_flops'],
            baseline_matrices=b['matrix_count'],optimized_matrices=w['matrix_count'],
            baseline_shapes=sorted(b['source_shapes']),optimized_shapes=sorted(w['source_shapes']),
            baseline_recompute_matrices=b['recompute_matrices'],optimized_recompute_matrices=w['recompute_matrices'],
            baseline_instance_dies=b['dies'],optimized_instance_dies=w['dies'],
            speedup=ratio,per_die_speedup=per_die))
    # Auxiliary controlled comparison: the same optimized kernels and Sigma,
    # with/without overlap. This differs from the requested independent
    # config_base*/config_W* comparison when meshes or batches change.
    controlled_base={}
    for c in optimized_configs:
        controlled_base.update(gemm_nodes({**c,'mode':'base','_controlled':True}))
    controlled=sum(controlled_base[k]['time_s']/optimized[k]['time_s'] for k in sorted(optimized))/len(optimized)
    return dict(mean_gemm_speedup=sum(r['speedup'] for r in records)/len(records),
        time_weighted_gemm_speedup=time_weighted_speedup(records),
        time_weighted_per_die_gemm_speedup=time_weighted_per_die_speedup(records),
        same_W_deployment_mean_overlap_speedup=controlled,
        gemm_operator_count=len(records),method='unweighted arithmetic mean of matched logical GEMM FLOP/s ratios; equal work reduces to baseline/optimized time',
        matching_key='phase, global layer index, GEMM name, role; recompute_fwd folds into fwd',
        baseline_unmatched=[list(k) for k in sorted(base.keys()-optimized.keys())],
        optimized_unmatched=[list(k) for k in sorted(optimized.keys()-base.keys())],
        selected_GEMMs=records,
        scope='logical GEMM service including attached TP and fused expert-boundary EP communication; standalone A2A/norm/softmax/optimizer excluded')
