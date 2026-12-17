"""One representative GEMM/submesh per shape within each complete workload case."""
from __future__ import annotations

import copy
from collections import defaultdict


def select_case_pairs(pairs,topologies,config_W):
    """Use only the chosen W deployment, without merging workload scenarios.

    Physical replicas are coverage, not separate operator experiments. Prefer
    the most frequent actual W topology; ties use coordinates then stable IDs.
    The end-to-end base/W traces remain untouched in the deployment export.
    """
    grouped=defaultdict(list)
    for pair in pairs:
        if pair['occurrences'].get('W',0):
            grouped[pair['M'],pair['N'],pair['K']].append(pair)
    total=sum(pair['analytic_gemm_work_s'].get('W',0) for pair in pairs)
    parent=config_W['parallelism']['logical_instance_shape']
    selected=[]
    for shape,items in sorted(grouped.items()):
        variants=defaultdict(list)
        for pair in items:
            key=pair['topology_id'],tuple(pair['EP_group_topology_ids']),pair['EP_TP_nesting']
            variants[key].append(pair)
        def geometry_key(entry):
            key,records=entry
            coordinates=tuple(map(tuple,topologies[key[0]]['rank_coordinates']))
            return (-sum(pair['occurrences'].get('W',0) for pair in records),coordinates,repr(key))
        _,records=min(variants.items(),key=geometry_key)
        representative=min(records,key=lambda pair:(-pair['occurrences'].get('W',0),pair['name'],pair['role'],pair['id']))
        record=copy.deepcopy(representative)
        topology=topologies[record['topology_id']]
        coverage=sum(pair['analytic_gemm_work_s'].get('W',0) for pair in items)
        record.update({
            'source_config':'config_W_star.json','source_config_id':config_W['id'],
            'scenario_parent_array':list(parent),
            'array_rows':topology['logical_shape'][0],'array_cols':topology['logical_shape'][1],
            'covered_operator_names':sorted({pair['name'] for pair in items}),
            'covered_roles':sorted({pair['role'] for pair in items}),
            'covered_W_pair_ids':sorted({pair['id'] for pair in items}),
            'covered_W_occurrences':sum(pair['occurrences'].get('W',0) for pair in items),
            'covered_W_analytic_gemm_work_s':coverage,
            'benchmark_work_share_W':coverage/total if total else 0,
            'selection_rule':'one valid M/N/K per complete scenario; most frequent W topology, then coordinates; most frequent actual W Sigma',
            'coverage_note':'Coverage aggregates all W executions of this valid shape; the selected physical placement/Sigma is a representative, not a replacement end-to-end deployment.'})
        selected.append(record)
    return selected
