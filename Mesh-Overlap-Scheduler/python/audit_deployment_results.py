"""Audit and consolidate analytical workload deployments; no simulation calls."""
from __future__ import annotations

import argparse
import ast
import csv
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

try:
    from .deployment_space import Hardware,Scenario,load_models,digest
except ImportError:
    from deployment_space import Hardware,Scenario,load_models,digest


def _write_csv(path,rows):
    if not rows:
        return
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def audit_weight_padding(config,model,topologies,checks):
    """Independently recompute physical parameter shapes and state capacity."""
    padded=config.get('weight_padding',False)
    p=config['parallelism']['dense_TP'];dp=config['parallelism']['DP']
    scenario=config['scenario'];training=scenario['phase']=='training'
    zero=config['parallelism']['ZeRO']
    factor=(16.0,4+12/dp,2+14/dp,16/dp)[zero] if training else 2.0
    for stage in config['stages']:
        original=0;extra=0
        for layer in stage['global_sigma_assignment']:
            original+=model.layer_parameters(layer['kind'])
            expected=0.0
            if padded:
                for name,k,n,role in model.projections(layer['kind']):
                    if model.mla and scenario['phase']=='decode' and name=='kv_b':
                        continue
                    ep=layer['EP_TP']
                    ranks=ep['TP'] if role=='routed' else p
                    resident=model.experts//ep['EP'] if role=='routed' else 1
                    blocks=(1 if model.id=='gpt3_175b' else 2) if name.endswith('up_gate') else (3 if name=='qkv' else 1)
                    kp=math.ceil(k/p)*p
                    np=blocks*math.ceil((n//blocks)/p)*p
                    expected+=(kp*np-k*n)*(model.experts if role=='routed' else 1)/p
            assert math.isclose(layer['parameter_padding_elements_per_die'],expected,abs_tol=1e-6)
            extra+=expected
            checks['padding_accounted_layers']+=1
        first=stage['layer_range'][0]==0;last=stage['layer_range'][1]==model.layers
        residual=model.residual_parameters
        hp=math.ceil(model.hidden/p)*p if padded else model.hidden
        vp=math.ceil(model.vocab/p)*p
        boundary_padding=hp*vp-model.hidden*model.vocab
        if model.tied_embeddings:
            boundary=residual+boundary_padding if first or last else 0
        else:
            boundary=(residual//2+(boundary_padding if padded else 0) if first else 0)
            boundary+=(residual-residual//2+boundary_padding if last else 0)
        expected_weight=math.ceil((original+boundary)*factor/p)+extra*factor
        assert math.isclose(stage['weight_and_training_state_bytes_per_die'],expected_weight,abs_tol=1)
        assert math.isclose(stage['layer_parameter_padding_state_bytes_per_die'],extra*factor,abs_tol=1)
        assert math.isclose(stage['peak_HBM_bytes_per_die'],stage['weight_and_training_state_bytes_per_die']+
                            stage['saved_activations_or_KV_bytes_per_die']+stage['transient_bytes_per_die'],abs_tol=1)
        all_kernels=[k for layer in stage['global_sigma_assignment'] for k in layer['GEMMs']]+stage['lm_head']
        for kernel in all_kernels:
            valid=kernel['parameter_valid_shape_KN'];physical=kernel['parameter_padded_shape_KN']
            if valid is None:
                continue
            k,n=valid;kp,np=physical
            assert kp>=k and np>=n
            if padded:
                ranks=len(topologies[kernel['topology_id']]['rank_coordinates'])
                alignment=kernel['parameter_alignment']
                assert alignment==p and alignment%ranks==0
                blocks=kernel['parameter_output_blocks']
                assert kp==math.ceil(k/alignment)*alignment
                assert np==blocks*math.ceil((n//blocks)/alignment)*alignment
            if kernel['role'] in ('fwd','recompute_fwd'):
                assert [kernel['padded_K'],kernel['padded_N']]==physical
            elif kernel['role']=='dX':
                assert [kernel['padded_N'],kernel['padded_K']]==physical
            elif kernel['role']=='dW':
                assert [kernel['padded_M'],kernel['padded_N']]==physical
            checks['padding_bound_GEMMs']+=1


def finalize(output: Path, expected_cases: int | None = None) -> dict:
    resolved=json.loads((output/'resolved_inputs.json').read_text())
    for name,expected in resolved['engine_source_digests'].items():
        assert digest((Path(__file__).parent/name).read_text())==expected,('source changed',name)
    hw=Hardware.from_dict(resolved['hardware'])
    catalog_path=Path(resolved['experiment']['model_manifest_directory'])
    if not catalog_path.is_absolute():
        catalog_path=Path(__file__).resolve().parents[2]/catalog_path
    catalog=load_models(catalog_path)
    model_map={m.id:m for m in catalog}
    checks=Counter(); pairs_table=[]; deployment_table=[]; case_arrays=[];configs_table=[]; cases=[]; pd=[]; selections=[]
    all_pairs_path=output/'all_gemm_submesh_pairs.jsonl'
    with all_pairs_path.open('w',encoding='utf-8') as all_pairs, (output/'all_deployment_gemm_submesh_pairs.jsonl').open('w',encoding='utf-8') as deployment_pairs:
        for directory in sorted(path.parent for path in output.glob('*/*/summary.json')):
            summary=json.loads((directory/'summary.json').read_text())
            scenario=Scenario(**summary['scenario'])
            topology_document=json.loads((directory/'topologies.json').read_text())
            topologies=topology_document['topologies']
            pairs=json.loads((directory/'deployment_gemm_submesh_pairs.json').read_text())['pairs']
            representatives=json.loads((directory/'gemm_submesh_pairs.json').read_text())['pairs']
            selected_by_id={pair['id']:pair for pair in representatives}
            assert len({(pair['M'],pair['N'],pair['K']) for pair in representatives})==len(representatives)
            assert {(p['M'],p['N'],p['K']) for p in representatives}=={(p['M'],p['N'],p['K']) for p in pairs if p['occurrences'].get('W',0)}
            for topology in topologies.values():
                coords=topology['rank_coordinates']
                assert len({tuple(c) for c in coords})==len(coords)
                assert all(0<=r<hw.die_rows and 0<=c<hw.die_cols for r,c in coords)
                min_r,min_c=min(c[0] for c in coords),min(c[1] for c in coords)
                bbox=[max(c[0] for c in coords)-min_r+1,max(c[1] for c in coords)-min_c+1]
                assert 1<=topology['logical_shape'][0]<=bbox[0]<=hw.die_rows
                assert 1<=topology['logical_shape'][1]<=bbox[1]<=hw.die_cols
                topology['physical_origin']=[min_r,min_c]
                topology['physical_bounding_box_shape']=bbox
                topology['physical_is_full_rectangle']=len(coords)==math.prod(bbox)
                assert len(coords)==len(topology['all_pairs_hops'])
                for i,row in enumerate(topology['all_pairs_paths']):
                    for j,path in enumerate(row):
                        assert path[0]==coords[i] and path[-1]==coords[j]
                        assert len(path)-1==topology['all_pairs_hops'][i][j]
                        assert all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(path,path[1:]))
                        assert all(tuple(c) not in hw.disabled_dies for c in path)
                        checks['physical_paths']+=1
            (directory/'topologies.json').write_text(json.dumps(topology_document,ensure_ascii=False,indent=2)+'\n')
            expected_occurrences={}
            for mode in ('base','W'):
                config=json.loads((directory/f'config_{mode}_star.json').read_text())
                parallel=config['parallelism'];stages=config['stages']
                shape=parallel['logical_instance_shape']
                assert 1<=shape[0]<=hw.die_rows and 1<=shape[1]<=hw.die_cols
                for coordinates in config['placement']['DP_replica_rank_coordinates']:
                    r0=min(c[0] for c in coordinates);c0=min(c[1] for c in coordinates)
                    assert coordinates==[[r0+i,c0+j] for i in range(shape[0]) for j in range(shape[1])]
                    checks['physical_instance_rectangles']+=1
                audit_weight_padding(config,model_map[config['model']],topologies,checks)
                assert parallel['wafer_count']==parallel['PP']==len(stages)
                assert stages[0]['layer_range'][0]==0
                assert stages[-1]['layer_range'][1]==summary['stats']['model_layers']
                assert all(a['layer_range'][1]==b['layer_range'][0] for a,b in zip(stages,stages[1:]))
                calls=0;selected=Counter();forward_nodes=single=non_megatron=trivial=0
                for stage in stages:
                    assert stage['peak_HBM_bytes_per_die']<=stage['usable_HBM_bytes_per_die']+1
                    assert len(stage['global_sigma_assignment'])==stage['layer_range'][1]-stage['layer_range'][0]
                    checks['HBM_feasible_stages']+=1
                    for layer in stage['global_sigma_assignment']:
                        fs={(k['name'],k['topology_id']):k for k in layer['GEMMs'] if k['role']=='fwd'}
                        for kernel in layer['GEMMs']:
                            assert kernel['topology_id'] in topologies
                            if kernel['role'] in ('dX','dW'):
                                fwd=fs[kernel['name'],kernel['topology_id']]
                                if kernel['role']=='dX':
                                    layout=fwd['weight_layout']
                                    assert kernel['weight_layout']=={'rows':layout['cols'],'cols':layout['rows'],
                                        'row_axis':layout['col_axis'],'col_axis':layout['row_axis']}
                                else:
                                    assert kernel['output_layout']==fwd['weight_layout']
                                checks['bound_backward_GEMMs']+=1
                            if kernel['role']=='fwd' and kernel['sigma']:
                                amount=kernel['multiplicity'];forward_nodes+=amount
                                single+=amount if kernel['feasible_forward_sigma_candidates']==1 else 0
                                comp=tuple(kernel['sigma']['comp'])
                                selected['+'.join(comp)+'/'+('bottom' if kernel['sigma']['comm'] is None
                                         else '+'.join(kernel['sigma']['comm']))]+=amount
                                count=len(topologies[kernel['topology_id']]['rank_coordinates'])
                                if count==1:
                                    trivial+=amount
                                else:
                                    expected=('k',) if kernel['name'].endswith(('down','o_proj')) else ('n',)
                                    non_megatron+=amount if comp!=expected else 0
                            calls+=kernel['multiplicity']
                    head_forward={(k['name'],k['topology_id']):k for k in stage['lm_head'] if k['role']=='fwd'}
                    for kernel in stage['lm_head']:
                        assert kernel['topology_id'] in topologies
                        if kernel['role'] in ('dX','dW'):
                            fwd=head_forward[kernel['name'],kernel['topology_id']]
                            layout=fwd['weight_layout']
                            expected=({'rows':layout['cols'],'cols':layout['rows'],
                                       'row_axis':layout['col_axis'],'col_axis':layout['row_axis']}
                                      if kernel['role']=='dX' else layout)
                            assert kernel['weight_layout' if kernel['role']=='dX' else 'output_layout']==expected
                            checks['bound_backward_GEMMs']+=1
                        calls+=kernel['multiplicity']
                expected_occurrences[mode]=calls*parallel['DP']*(parallel['micro_batches'] if scenario.phase=='training' else 1)
                peak=max(s['peak_HBM_bytes_per_die'] for s in stages)
                configs_table.append({'model':config['model'],'scenario':scenario.key,'mode':mode,
                    'TP':parallel['dense_TP'],'array_rows':shape[0],'array_cols':shape[1],
                    'DP':parallel['DP'],'PP':parallel['PP'],
                    'wafers':parallel['wafer_count'],'ZeRO':parallel['ZeRO'],'FSDP':parallel['FSDP'],
                    'weight_padding':config.get('weight_padding',False),
                    'recompute':parallel['recompute'],'objective_s':config['objective_time_s'],
                    'tokens_per_s':config['tokens_per_s'],'max_HBM_GB_per_die':peak/1e9,
                    'file':str((directory/f'config_{mode}_star.json').relative_to(output))})
                selections.append({'model':summary['model'],'scenario':scenario.key,'mode':mode,
                    'learned_forward_nodes_weighted_by_expert_multiplicity':forward_nodes,
                    'single_forward_candidate_nodes':single,'single_die_nodes':trivial,
                    'non_Megatron_compute_partitions':non_megatron,
                    'sigma_distribution':json.dumps(dict(selected),ensure_ascii=False)})
            assert all(p['source_config_id']==config['id'] and p['scenario_parent_array']==shape for p in representatives)
            assert sum(p['covered_W_occurrences'] for p in representatives)==expected_occurrences['W']
            assert math.isclose(sum(p['benchmark_work_share_W'] for p in representatives),1,abs_tol=1e-10)
            coverage=[identity for p in representatives for identity in p['covered_W_pair_ids']]
            assert len(set(coverage))==len(coverage)
            assert set(coverage)=={p['id'] for p in pairs if p['occurrences'].get('W',0)}
            case_arrays.append({'model':summary['model'],'scenario':scenario.key,'phase':scenario.phase,
                                'sequence_length':scenario.sequence_length,'context_length':scenario.context_length,
                                'global_batch':scenario.global_batch,'array_rows':shape[0],'array_cols':shape[1],
                                'array_dies':math.prod(shape),'DP':parallel['DP'],'PP':parallel['PP'],
                                'source_config':str((directory/'config_W_star.json').relative_to(output)),
                                'representative_GEMMs':len(representatives)})
            checks['single_array_cases']+=1
            actual=Counter();shares=Counter()
            for pair in pairs:
                topology=topologies[pair['topology_id']]
                pair['execution_kind']=('distributed_batched_attention' if pair['sigma'] is None
                                        else 'SPMD_GEMM')
                if pair['sigma'] is None:
                    pair['execution_note']='Per-head matrix shape and global batch multiplicity; head/query ownership is in input_layout. This is not one matrix cooperatively computed over the entire submesh.'
                assert all(key in topologies for key in pair['EP_group_topology_ids'])
                for mode,count in pair['occurrences'].items():
                    actual[mode]+=count
                for mode,share in pair['normalized_gemm_work_share'].items():
                    shares[mode]+=share
                ep_max=max((topologies[key]['max_pair_hops'] for key in pair['EP_group_topology_ids']),default=0)
                row={'model':summary['model'],'scenario':scenario.key,'phase':scenario.phase,
                    'pair_id':pair['id'],'name':pair['name'],'role':pair['role'],
                    'execution_kind':pair['execution_kind'],
                    'M':pair['M'],'N':pair['N'],'K':pair['K'],
                    'padded_M':pair['padded_M'],'padded_N':pair['padded_N'],'padded_K':pair['padded_K'],
                    'logical_grid_shape':json.dumps(topology['logical_shape']),
                    'physical_bounding_box_shape':json.dumps(topology['physical_bounding_box_shape']),
                    'physical_is_full_rectangle':topology['physical_is_full_rectangle'],
                    'submesh_dies':len(topology['rank_coordinates']),
                    'max_TP_pair_hops':topology['max_pair_hops'],'max_EP_pair_hops':ep_max,
                    'EP_TP_nesting':pair['EP_TP_nesting'],
                    'selected_by':','.join(pair['selected_by']),
                    'base_occurrences':pair['occurrences'].get('base',0),
                    'W_occurrences':pair['occurrences'].get('W',0),
                    'sigma':json.dumps(pair['sigma'],ensure_ascii=False),
                    'parameter_valid_shape_KN':json.dumps(pair.get('parameter_valid_shape_KN')),
                    'parameter_padded_shape_KN':json.dumps(pair.get('parameter_padded_shape_KN')),
                    'parameter_output_blocks':pair.get('parameter_output_blocks',1),
                    'parameter_alignment':pair.get('parameter_alignment',1),
                    'topology_file':str((directory/'topologies.json').relative_to(output)),
                    'topology_id':pair['topology_id'],
                    'pair_file':str((directory/'deployment_gemm_submesh_pairs.json').relative_to(output))}
                deployment_table.append(row)
                deployment_pairs.write(json.dumps({'workload_pair_id':summary['model']+':'+scenario.key+':'+pair['id'],
                    'result_directory':str(directory.relative_to(output)),**pair},ensure_ascii=False,allow_nan=False)+'\n')
                if pair['id'] in selected_by_id:
                    representative=selected_by_id[pair['id']]
                    selected_row={**row,'array_rows':representative['array_rows'],'array_cols':representative['array_cols'],
                                  'scenario_parent_array':json.dumps(shape),'source_config':'config_W_star.json',
                                  'covered_operator_names':','.join(representative['covered_operator_names']),
                                  'covered_roles':','.join(representative['covered_roles']),
                                  'covered_W_occurrences':representative['covered_W_occurrences'],
                                  'benchmark_work_share_W':representative['benchmark_work_share_W'],
                                  'pair_file':str((directory/'gemm_submesh_pairs.json').relative_to(output))}
                    pairs_table.append(selected_row)
                    all_pairs.write(json.dumps({'workload_pair_id':summary['model']+':'+scenario.key+':'+pair['id'],
                        'result_directory':str(directory.relative_to(output)),**representative,
                        'execution_kind':pair['execution_kind']},ensure_ascii=False,allow_nan=False)+'\n')
            assert dict(actual)==expected_occurrences,(directory,actual,expected_occurrences)
            assert all(math.isclose(share,1,abs_tol=1e-10) for share in shares.values())
            assert summary['W_lower_s']<=summary['base_s']+max(1e-12,summary['base_s']*1e-10)
            cases.append({'model':summary['model'],'scenario':scenario.key,'base_s':summary['base_s'],
                          'W_s':summary['W_lower_s'],'pair_count':len(representatives)})
            checks['cases']+=1;checks['pairs']+=len(representatives)
            checks['deployment_pairs']+=len(pairs)
            checks['single_submesh_GEMMs']+=len(representatives)
            checks['topologies']+=len(topologies)
    if expected_cases is not None:
        assert len(cases)==expected_cases,(len(cases),expected_cases)
    _write_csv(output/'all_gemm_submesh_pairs.csv',pairs_table)
    _write_csv(output/'all_deployment_gemm_submesh_pairs.csv',deployment_table)
    _write_csv(output/'case_mesh_configs.csv',case_arrays)
    _write_csv(output/'submesh_options_per_gemm.csv',[{**row,'submesh_variants':1} for row in pairs_table])
    counts=[]
    for model in sorted({r['model'] for r in pairs_table}):
        for phase in ('training','prefill','decode','inference'):
            selected=[r for r in pairs_table if r['model']==model and
                      (r['phase']==phase or phase=='inference' and r['phase'] in ('prefill','decode'))]
            counts.append({'model':model,'phase':phase,'scenario_representative_GEMMs':len(selected),
                           'unique_valid_MNK':len({(r['M'],r['N'],r['K']) for r in selected}),
                           'unique_padded_MNK':len({(r['padded_M'],r['padded_N'],r['padded_K']) for r in selected})})
    _write_csv(output/'gemm_counts.csv',counts)
    _write_csv(output/'optimal_configs.csv',configs_table)
    _write_csv(output/'sigma_selection.csv',selections)
    # PD pools are deliberately independent: no request mix or output-length
    # distribution was provided. Handoff is reported separately, not counted
    # as GEMM overlap gain or silently omitted from serving-level accounting.
    catalog_path=Path(resolved['experiment']['model_manifest_directory'])
    if not catalog_path.is_absolute():
        catalog_path=Path(__file__).resolve().parents[2]/catalog_path
    catalog=load_models(catalog_path)
    for model in catalog:
        assert digest(json.loads(Path(model.source_manifest).read_text()))==resolved['model_manifest_digests'][model.id]
    model_map={m.id:m for m in catalog}
    (output/'model_catalog.json').write_text(json.dumps([asdict(m) for m in catalog],ensure_ascii=False,indent=2)+'\n')
    for row in configs_table:
        if not row['scenario'].startswith('decode'):
            continue
        config=json.loads((output/row['file']).read_text())
        sc=config['scenario'];model=model_map[row['model']]
        width=model.kv_rank+model.rope_dim if model.mla else 2*model.kv_heads*model.head_dim
        kv_bytes=model.layers*sc['context_length']*width*2
        pre=next((c for c in configs_table if c['model']==row['model'] and c['mode']==row['mode'] and
                  c['scenario'].startswith('prefill_'+sc['tag']+'_')),None)
        pd.append({'model':row['model'],'context':sc['context_length'],'decode_batch':sc['global_batch'],
                   'mode':row['mode'],'prefill_config':pre['file'] if pre else None,'decode_config':row['file'],
                   'resource_pools':'disjoint wafer pools; PP within each pool; per-phase latency optimum',
                   'total_wafers':row['wafers']+(pre['wafers'] if pre else 0),
                   'prefill_wafer_ids':list(range(pre['wafers'])) if pre else [],
                   'decode_wafer_ids':list(range(pre['wafers'] if pre else 0,
                                                (pre['wafers'] if pre else 0)+row['wafers'])),
                   'KV_handoff_bytes_per_request':kv_bytes,
                   'KV_handoff_lower_time_s':kv_bytes/hw.inter_wafer_bandwidth_bytes_s+hw.inter_wafer_latency_s,
                   'serving_TTFT_with_exposed_KV_s':(pre['objective_s']+kv_bytes/hw.inter_wafer_bandwidth_bytes_s+
                                                    hw.inter_wafer_latency_s) if pre else None,
                   'joint_goodput_optimized':False})
    (output/'pd_deployments.json').write_text(json.dumps(pd,ensure_ascii=False,indent=2)+'\n')
    report={'schema_version':'mesh_overlap.deployment_audit.v1','checks':dict(checks),
            'simulation_invoked':False,'all_checks_passed':True,
            'current_engine_digests_verified':True,'model_manifests_verified':len(catalog),
            'assumptions':resolved['experiment'].get('parameter_provenance',{}),
            'optimality_scope':'configured SPMD topology and analytical cost/memory domain; no simulator confirmation'}
    history_path=output/'run_history.json'
    if history_path.exists():
        history=json.loads(history_path.read_text())
        old=history['previous_resolved_inputs']
        assert all(old[key]==resolved[key] for key in ('hardware','experiment','domain'))
        assert all(old['engine_source_digests'][key]==resolved['engine_source_digests'][key]
                   for key in ('deployment_space.py','paper_scheduler.py'))
        if old['engine_source_digests']['deployment_dp.py']!=resolved['engine_source_digests']['deployment_dp.py']:
            previous_source=(output/history['previous_cost_source_path']).read_text()
            assert digest(previous_source)==old['engine_source_digests']['deployment_dp.py']
            previous_tree=ast.parse(previous_source)
            current_tree=ast.parse((Path(__file__).parent/'deployment_dp.py').read_text())
            current_tree.body=[node for node in current_tree.body if not
                               (isinstance(node,ast.FunctionDef) and
                                node.name in ('_pick_linear_chain','_mla_qkv_variants'))]
            layer=next(node for node in current_tree.body if isinstance(node,ast.FunctionDef) and node.name=='layer_plans')
            normalized=[];replaced=0
            for node in layer.body:
                if (isinstance(node,ast.If) and ast.unparse(node.test)=='model.mla'):
                    normalized.extend(node.orelse);replaced+=1
                else:
                    normalized.append(node)
            layer.body=normalized
            assert replaced==1
            assert ast.dump(current_tree)==ast.dump(previous_tree),'non-MLA formula changed'
            for case_path in history['completed_under_previous_solver']:
                summary=json.loads((output/case_path).read_text())
                assert not model_map[summary['model']].mla,'MLA result must be recomputed'
            report['reused_non_MLA_cost_formula_AST_identical']=True
        report['equivalent_solver_revision_reused_cases']=len(history['completed_under_previous_solver'])
        report['reused_cases_cost_and_space_identical']=True
        if history.get('previous_equivalent_search_source_path'):
            snapshot=(output/history['previous_equivalent_search_source_path']).read_text()
            assert digest(snapshot)==history['equivalent_search_solver_revisions'][-1]
            report['equivalent_search_solver_snapshot_verified']=True
        if history.get('exported_case_search_solver_digests'):
            provenance=history['exported_case_search_solver_digests']
            assert set(provenance)=={str(p.relative_to(output)) for p in output.glob('*/*/summary.json')}
            allowed=set(history['equivalent_search_solver_revisions'])|{old['engine_source_digests']['deployment_search.py']}
            assert set(provenance.values())<=allowed
            report['case_solver_provenance_verified']=len(provenance)
    (output/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    # A standalone audit also reconstructs the index from complete case files,
    # including cases produced by independent identical search processes.
    try:
        from .deployment_search import _write_index
    except ImportError:
        from deployment_search import _write_index
    _write_index(output,resolved['input_digest'],
                 [str(path) for path in output.glob('*/*/summary.json')])
    model_counts=Counter(case['model'] for case in cases)
    max_ep=max((row['max_EP_pair_hops'] for row in pairs_table),default=0)
    verification_links=[f'[{label}]({name})' for label,name in (
        ('完整单元测试','unit_tests.log'),('另一硬件的 CLI 检查','custom_hardware_cli_check.log'),
        ('MLA 联合 DP 对照','mla_joint_dp_regression.json'),
        ('原生/Python 前沿一致性','native_frontier_check.json')) if (output/name).exists()]
    readme=[
        '# 全局 Σ 部署搜索结果', '',
        f'已完成 {len(cases)} 个场景、{len(configs_table)} 份独立最优配置；主表有 {len(pairs_table)} 个单一阵列代表 GEMM，完整部署轨迹有 {len(deployment_table)} 条配对。',
        '所有结果均为解析搜索，没有调用仿真器。最优性限于配置中明确的 SPMD 拓扑与解析代价/内存模型。', '',
        (f'本轮允许普通权重 padding，{sum(bool(row["weight_padding"]) for row in configs_table)} 份最优配置选中统一实例 TP 对齐存储，其余保留精确存储。前向、dX、dW 共享物理参数形状；padding 开销计入时间、容量和同步。'
         if resolved['domain'].get('weight_padding') else '本轮普通权重维使用精确存储。'), '',
        '| 数据 | 入口 |', '|---|---|',
        '| 每场景 base/W 最优配置概览 | [optimal_configs.csv](optimal_configs.csv) |',
        '| 每个完整场景唯一主阵列（config_W） | [case_mesh_configs.csv](case_mesh_configs.csv) |',
        '| 每个场景的每个 GEMM 唯一阵列 | [submesh_options_per_gemm.csv](submesh_options_per_gemm.csv) |',
        '| 每场景时间、并行度、搜索耗时 | [index.csv](index.csv) |',
        '| 所有 GEMM–submesh 配对摘要 | [all_gemm_submesh_pairs.csv](all_gemm_submesh_pairs.csv) |',
        '| 配对完整元数据、Σ、布局、出现次数、部署位置 | [all_gemm_submesh_pairs.jsonl](all_gemm_submesh_pairs.jsonl) |',
        '| 未删减的 base/W 实际部署配对 | [all_deployment_gemm_submesh_pairs.csv](all_deployment_gemm_submesh_pairs.csv) |',
        '| Σ 选择分布 | [sigma_selection.csv](sigma_selection.csv) |',
        '| P/D 独立资源池与 KV handoff | [pd_deployments.json](pd_deployments.json) |',
        '| 冻结输入和源代码/模型 digest | [resolved_inputs.json](resolved_inputs.json) |',
        '| 容量、权重绑定、路径、次数审计 | [validation.json](validation.json) |', '',
        '每个 `<model>/<scenario>/` 中的 `config_base_star.json`、`config_W_star.json` 保存逐 stage、逐层的全局 Σ；',
        '`gemm_submesh_pairs.json` 按该场景的有效 M/N/K 各取一个实际 W 代表配对；`deployment_gemm_submesh_pairs.json` 保留完整 base/W 并集。',
        '代表选择优先 W 中出现次数最多的实际拓扑，平局按坐标/稳定 ID；不跨场景合并。主阵列是 W 实例矩形，MoE 子算子仍使用其中的 EP–TP 子组。',
        '`benchmark_work_share_W` 汇总该形状全部实际 W 执行的权重；原 `normalized_gemm_work_share` 只描述被选记录自身在完整轨迹中的贡献。',
        '`topologies.json` 保存真实 rank 坐标、每对 die 的 hop 和完整路径。',
        '汇总表的 `execution_kind` 区分 learned SPMD GEMM 与按 head/query 分配的 batched attention；后者形状为每个 head 的全局矩阵，不能当作一个跨全部 die 的普通 GEMM。',
        f'本次选中配对的 EP 组最大两点距离为 {max_ep} hop。实例阵列为实际矩形，各轴不超过硬件上限；EP–TP 子组可跨 hop，请按路径重建通信。', '',
        '| 模型 | 完成场景数 |', '|---|---|',
        *[f'| {name} | {count} |' for name,count in sorted(model_counts.items())], '',
        'SS/LS 按论文取 2048/32768，decode batch 为 64/512。训练 global batch=4、micro-batch=1、prefill batch=1 是已记录的补充设置；论文未明确全部 batch 参数。',
        '未限制 wafer/PP/DP 度。采用仅 PP 跨 wafer、每 stage 一张 wafer、DP 在 stage wafer 内的部署策略；wafer 数等于 PP。',
        '因此训练最短时间的最优点可能使用较多 wafer。`summary.json` 同时保存 `resource_pareto_base/W`，便于按资源预算重跑受限搜索。',
        'W 时间是理想重叠下界，base 时间是串行相加解析值；这里的两者比值不是实测加速比。', '',
        ('验证日志：'+'、'.join(verification_links)+'。') if verification_links else '', '',
        '复现命令见上一级 [README.md](../README.md)，详细搜索域与代价见 [DEPLOYMENT_SEARCH.md](../../../Mesh-Overlap-Scheduler/DEPLOYMENT_SEARCH.md)。',
    ]
    if (output/'comparison_reference.json').exists():
        readme.extend(['', '与原实验的对照：', '',
                       '- [96 份配置的时间/并行度比较](padding_comparison.csv)',
                       '- [die 组分布变化](padding_submesh_distribution.csv)',
                       '- [各模型训练/prefill/decode 的形状与配对数](gemm_counts.csv)',
                       '- [比较审计汇总](padding_comparison.json)',
                       '- [原精确权重实验](../res_no_weight_padding/README.md)'])
    if (output/'geometry_reference.json').exists():
        readme.extend(['','几何约束修正对照：','',
                       '- [96 份配置的阵列/时间变化](geometry_comparison.csv)',
                       '- [单一阵列及尺寸限制核验](geometry_comparison.json)',
                       '- [已归档的折叠网格实验](../res_padding_folded/README.md)'])
    (output/'README.md').write_text('\n'.join(readme)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('exps/new_exp1/res'))
    parser.add_argument('--expected-cases',type=int)
    args=parser.parse_args()
    print(json.dumps(finalize(args.output,args.expected_cases),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
