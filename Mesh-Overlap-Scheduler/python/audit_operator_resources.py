"""Check exported physical demands and accounting independently of outer DP."""
import math
from collections import Counter
from deployment_space import Hardware
from realistic_deployment import reserved_hardware


def _close(a,b):
    if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-13):
        raise AssertionError(f'operator resource accounting mismatch: {a} != {b}')


def audit_config(config, hw, serving):
    checks=Counter()
    if config['operator_model_version']!='resource_replay_h1024_v1':
        raise AssertionError('old operator model in corrected deployment')
    if config['scenario']['phase']!='training':
        hw=reserved_hardware(hw,serving['kv_bandwidth_fraction'])
    for stage in config['stages']:
        for kernels in [stage['lm_head'],*(l['GEMMs'] for l in stage['global_sigma_assignment'])]:
            for k in kernels:
                audits=k['resource_audit_per_matrix'];r=audits['W'];b=audits['base']
                _close(k['HBM_service_s'],k['HBM_bytes_per_die_per_matrix']*k['multiplicity']/hw.hbm_bandwidth_per_die)
                checks['HBM_service_once']+=1
                if r is None:
                    _close(k['T_base_s'],k['T_W_s'])
                    checks['attention_no_collective_credit']+=1
                    continue
                count=k['multiplicity'];common=k['HBM_service_s']+k['padding_transform_s']
                _close(k['T_W_s'],r['time_s']*count+common)
                _close(k['T_base_s'],b['serial_s']*count+common)
                _close(k['same_schedule_T_base_s'],r['serial_s']*count+common)
                _close(r['serial_s'],r['isolated_compute_s']+r['isolated_collective_s'])
                floor=max((value/hw.bandwidth((tuple(edge[0]),tuple(edge[1])))
                           for edge,value in r['directed_link_loads']),default=0.)
                _close(floor,r['route_floor_s'])
                if r['time_s']+1e-13<r['resource_floor_s']:
                    raise AssertionError('GEMM faster than a physical resource bound')
                if r['serial_s']/r['time_s']>2+1e-9:
                    raise AssertionError('same-phase overlap exceeds two-phase ceiling')
                if k['T_W_s']>k['T_base_s']+1e-12:
                    raise AssertionError('serial fallback was not retained')
                checks['physical_resource_floor_and_serial_accounting']+=1
                if r['attached_a2a']:
                    if not k['name'].startswith('expert_') or k['role']=='dW':
                        raise AssertionError('EP fusion attached to an incorrect GEMM boundary')
                    if r['buffering_bytes']+r['a2a_buffering_bytes']>hw.sram_bytes_per_die:
                        raise AssertionError('TP+EP buffering exceeds SRAM')
                    checks['fused_EP_boundary']+=1
    return checks


def audit_tp_constraints(config, limits, topologies):
    """Check configured lower bounds against both declared and physical groups."""
    minimum=limits.get('min_tp_degree',1)
    expert_minimum=limits.get('min_expert_tp_degree',1)
    expected={'min_tp_degree':minimum,'min_expert_tp_degree':expert_minimum}
    declared=config.get('search_constraints',{'min_tp_degree':1,'min_expert_tp_degree':1})
    if declared!=expected:
        raise AssertionError('exported TP constraints differ from experiment')
    if config['parallelism']['dense_TP']<minimum:
        raise AssertionError('parent/dense TP below configured minimum')
    checks=Counter(TP_minimum_configs=1)
    for stage in config['stages']:
        for layer in stage['global_sigma_assignment']:
            if layer['EP_TP']:
                if layer['EP_TP']['TP']<expert_minimum:
                    raise AssertionError('expert TP below configured minimum')
                checks['expert_TP_minimum_groups']+=1
        for kernels in [stage['lm_head'],*(l['GEMMs'] for l in stage['global_sigma_assignment'])]:
            for k in kernels:
                required=expert_minimum if k['name'].startswith('expert_') else minimum
                if len(topologies[k['topology_id']]['rank_coordinates'])<required:
                    raise AssertionError('actual GEMM physical group below TP minimum')
                checks['kernel_TP_minimum_groups']+=1
    return checks
