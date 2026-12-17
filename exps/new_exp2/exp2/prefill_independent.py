"""Prefill capacity at a fixed instance, decoupled from joint PD selection.

The joint PD search maximizes min(P, D, KV) and, on ties, prefers the smaller
prefill batch, so its prefill side is slack rather than a prefill measurement.
Here base and W are re-solved with the deployment search's own instance solver
at the same mesh shape and batch, so only the operator schedule differs.
"""
from __future__ import annotations

from collections import Counter
import math

from deployment_space import Scenario
from realistic_deployment import instance_profiles, reserved_hardware


def _resolve(model, hw, serving, shape, batch, length, tag):
    service_hw=reserved_hardware(hw,serving['kv_bandwidth_fraction'])
    scenario=Scenario('prefill',length,batch,0,tag=tag)
    found=instance_profiles(model,service_hw,scenario,tuple(shape),Counter(),
        serving.get('min_tp_degree',1),serving.get('min_expert_tp_degree',1))
    if set(found)!={'base','W'}:
        raise ValueError(f'prefill instance {shape} b={batch} is not solvable for both modes')
    return {mode:found[mode].objective_s for mode in ('base','W')}


def same_instance_point(model, hw, serving, config):
    """Re-solve both modes at the (shape, batch) of one saved prefill config."""
    shape=config['parallelism']['logical_instance_shape'];sc=config['scenario']
    times=_resolve(model,hw,serving,shape,sc['global_batch'],sc['sequence_length'],sc['tag'])
    owner=config['mode']
    if not math.isclose(times[owner],config['objective_time_s'],rel_tol=1e-9,abs_tol=1e-15):
        raise ValueError(f'prefill re-solve does not reproduce saved {owner} time: '
                         f'{times[owner]} vs {config["objective_time_s"]}')
    batch,length=sc['global_batch'],sc['sequence_length']
    rate={mode:batch*length/t for mode,t in times.items()}
    return dict(instance_shape=list(shape),instance_dies=math.prod(shape),batch=batch,
        prompt_length=length,T_base_s=times['base'],T_W_s=times['W'],
        prompt_tokens_per_s_base=rate['base'],prompt_tokens_per_s_W=rate['W'],
        speedup=times['base']/times['W'],point_source=f'{owner} joint PD prefill instance',
        TTFT_SLO_s=serving['ttft_limits_s'][sc['tag']],
        base_meets_TTFT_SLO=times['base']<=serving['ttft_limits_s'][sc['tag']])
