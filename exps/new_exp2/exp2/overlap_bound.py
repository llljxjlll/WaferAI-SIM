"""Ideal-overlap upper bound on system speedup for the searched W partition.

For every GEMM of the saved W deployment, keep its Sigma, orientation, mesh and
multiplicity, but replace the scheduled time with perfect overlap of compute
and the GEMM's own collective:

    T_ideal = max(isolated_compute, isolated_collective) * multiplicity
              + HBM_service + padding_transform

HBM initial-shard service stays serialized, as in the operator model. GEMMs
without a W resource replay (attention without an attached collective) keep
T_W. All non-GEMM terms (conversions, norms, loss, embedding, PP boundary,
FSDP, DP/optimizer tail, KV transfer) are unchanged.

Stage cost is additive in kernel times (deployment_dp.linear_variants), and
EP groups run concurrently (slowest group), so each stage shrinks by exactly
the critical-path GEMM saving.
"""
from __future__ import annotations


def ideal_kernel_time(k):
    r=k['resource_audit_per_matrix']['W']
    if r is None:
        return k['T_W_s']
    ideal=(max(r['isolated_compute_s'],r['isolated_collective_s'])*k['multiplicity']
           +k['HBM_service_s']+k['padding_transform_s'])
    if ideal>k['T_W_s']*(1+1e-9):
        raise ValueError(f"ideal overlap slower than W schedule for {k['name']}/{k['role']}")
    return ideal


def _critical(kernels,time):
    experts={};ordinary=0.0
    for k in kernels:
        if k['name'].startswith('expert_'):
            experts[k['topology_id']]=experts.get(k['topology_id'],0.0)+time(k)
        else:
            ordinary+=time(k)
    return ordinary+max(experts.values(),default=0.0)


def ideal_stage_times(config):
    if config['mode']!='W':
        raise ValueError('the bound is defined on the searched W partition')
    result=[]
    for stage in config['stages']:
        saving=0.0
        for layer in stage['global_sigma_assignment']:
            saving+=(_critical(layer['GEMMs'],lambda k:k['T_W_s'])
                     -_critical(layer['GEMMs'],ideal_kernel_time))
        saving+=sum(k['T_W_s']-ideal_kernel_time(k) for k in stage['lm_head'])
        if saving<-1e-12 or saving>stage['stage_time_s']:
            raise ValueError('invalid ideal-overlap stage saving')
        result.append(stage['stage_time_s']-saving)
    return result


def training_bound(config, baseline_tokens_per_s):
    p=config['parallelism'];s=config['scenario']
    stages=ideal_stage_times(config)
    tail=max(stage['exposed_DP_and_optimizer_s'] for stage in config['stages'])
    seconds=(p['micro_batches']+p['PP']-1)*max(stages)+tail
    rate=s['global_batch']*s['sequence_length']/seconds
    return dict(iteration_s=seconds,tokens_per_s=rate,speedup=rate/baseline_tokens_per_s)


def joint_pd_bound(prefill, decode, optimized, baseline, headroom):
    """Same W fleet, batches and KV transport; only GEMM schedules idealized."""
    pc=sum(ideal_stage_times(prefill));dc=sum(ideal_stage_times(decode))
    p_capacity=optimized['prefill_replicas']*optimized['prefill_batch']/pc
    d_capacity=optimized['decode_replicas']*optimized['decode_batch']/(optimized['decode_steps']*dc)
    admitted=headroom*min(p_capacity,d_capacity,optimized['KV_capacity_requests_s'])
    return dict(prefill_instance_s=pc,decode_step_s=dc,prefill_capacity_requests_s=p_capacity,
        decode_capacity_requests_s=d_capacity,requests_per_s=admitted,
        output_tokens_per_s=optimized['output_tokens']*admitted,
        speedup=admitted/baseline['requests_per_s'],
        decode_capacity_speedup=d_capacity/baseline['decode_capacity_requests_s'])
