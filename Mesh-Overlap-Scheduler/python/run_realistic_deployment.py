"""Run resource-bounded training and joint PD deployment experiments."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import time

from deployment_space import Hardware, load_models, digest
from deployment_search import DeploymentResult, Domain, export_result
from realistic_deployment import search_training, search_pd, place_instance
from audit_deployment_results import _write_csv, audit_weight_padding
from audit_operator_resources import audit_config, audit_tp_constraints

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('deployment_space.py','deployment_dp.py','deployment_search.py','deployment_pair_selection.py',
           'paper_scheduler.py','intra_die_model.py','operator_cost.py','physical_collectives.py','native_fluid.py','resource_replay.cpp','audit_operator_resources.py','deployment_frontier.cpp','realistic_deployment.py','run_realistic_deployment.py')


def write_json(path,value):
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def placement_dict(p):
    return {phase:[{'wafer':w,'shape':g.logical_shape,'rank_coordinates':g.coords}
                   for w,g in groups] for phase,groups in (('prefill',p.prefill),('decode',p.decode))}


def decorate(result, directory, objective, budget, metrics, fleet=None):
    summary = export_result(result,directory)
    summary.pop('independently_optimal_speedup_upper_bound',None)
    summary.pop('independently_optimized_time_ratio',None)
    summary.update(objective=objective,wafer_budget=budget,metrics=metrics,
                   optimality_scope='exact outer layout/EP/PP DP over returned resource-projected operator choices; batch menus and canonical rectangle placement restricted; aggregate replay is analytical, not a cycle/resource-DAG optimum')
    if fleet:
        summary['joint_PD'] = fleet
    write_json(directory/'summary.json',summary)
    for mode in ('base','W'):
        path = directory/f'config_{mode}_star.json'
        cfg = json.loads(path.read_text())
        cfg['deployment_objective'] = objective
        cfg['wafer_budget'] = budget
        cfg['deployment_metrics'] = metrics[mode]
        cfg['instance_service_time_s'] = cfg['objective_time_s']
        if fleet:
            cfg['placement']['PD_mode'] = 'joint disaggregated fleet within a shared wafer budget'
            cfg['placement']['fleet'] = fleet[mode]['placement']
            cfg['placement']['representative_fleet_wafer'] = fleet[mode]['placement'][result.scenario.phase][0]['wafer']
            cfg['placement']['cross_wafer_parallelism'] = 'independent PD replicas; each instance PP=1'
            cfg['placement']['fleet_replica_note'] = 'Global Sigma is identical for all replicas; operator traces describe one representative instance at its actual selected origin. Fleet placements contain all replica coordinates.'
            cfg['metric'] = 'TTFT_service_without_KV' if result.scenario.phase=='prefill' else 'worst_context_TPOT_service'
        write_json(path,cfg)
    return summary


def run_job(args):
    model,hw,settings,tag,length,kind,output,fingerprint,resume = args
    directory = output/model.id
    marker = directory/f'{kind}_{tag}_complete.json'
    if resume and marker.exists():
        previous = json.loads(marker.read_text())
        if previous['fingerprint'] != fingerprint:
            raise ValueError('refusing to mix different source/input fingerprints')
        return previous
    start = time.monotonic()
    print(f'START {model.id} {tag} {kind}',flush=True)
    paths = []
    if kind=='training':
        result = search_training(model,hw,settings['training'],length,tag)
        metrics = {mode:{'tokens_per_s':c.throughput_per_s,'iteration_s':c.objective_s,
                         'global_batch':settings['training']['global_batch'],
                         'micro_batch':sc.micro_batch,'used_wafers':c.wafer_count}
                   for mode,c,sc in (('base',result.config_base,result.scenario_base),('W',result.config_W,result.scenario_W))}
        path = directory/f'training_{tag}_s{length}'
        decorate(result,path,'maximize_training_tokens_per_s_at_fixed_global_batch_and_wafer_budget',
                 settings['training']['wafer_budgets'][model.id],metrics)
        paths.append(str(path.relative_to(output)))
        pd = None
    else:
        winners,service_hw,stats = search_pd(model,hw,settings['serving'],length,tag)
        fleet = {mode:{'placement':placement_dict(v[2]),'metrics':v[3],
                       'prefill_batch':v[0][1].global_batch,'decode_batch':v[1][1].global_batch}
                 for mode,v in winners.items()}
        metrics = {mode:v[3] for mode,v in winners.items()}
        for index,phase in enumerate(('prefill','decode')):
            bs = winners['base'][index][1]; ws = winners['W'][index][1]
            bc = place_instance(winners['base'][index][0],getattr(winners['base'][2],phase)[0][1])
            wc = place_instance(winners['W'][index][0],getattr(winners['W'][2],phase)[0][1])
            result = DeploymentResult(model,ws,service_hw,Domain(weight_padding=True,max_wafers=1,pp_degrees=(1,),
                min_tp_degree=settings['serving'].get('min_tp_degree',1),
                min_expert_tp_degree=settings['serving'].get('min_expert_tp_degree',1)),
                                      bc,wc,(bc,),(wc,),(),(),stats,bs,ws)
            path = directory/f'{phase}_{tag}_s{length}'
            decorate(result,path,'maximize_joint_PD_service_capacity_under_shared_budget_and_service_SLOs',
                     settings['serving']['wafer_budgets'][model.id],metrics,fleet)
            paths.append(str(path.relative_to(output)))
        pd = dict(model=model.id,tag=tag,prompt_length=length,output_tokens=settings['serving']['output_tokens'],
                  wafer_budget=settings['serving']['wafer_budgets'][model.id],
                  objective='SLO-constrained deterministic capacity proxy; no queue/tail model',
                  joint_goodput_optimized=False,joint_service_capacity_optimized=True,
                  modes=fleet,stats=stats,simulation_invoked=False)
        write_json(directory/f'pd_{tag}.json',pd)
    completed = dict(fingerprint=fingerprint,model=model.id,tag=tag,kind=kind,cases=paths,
                     pd=pd,wall_time_s=time.monotonic()-start)
    write_json(marker,completed)
    print(f'DONE {model.id} {tag} {kind}: {completed["wall_time_s"]:.1f}s',flush=True)
    return completed


def consolidate(output,completed,models,hw,settings,fingerprint):
    case_rows=[];configs=[];pairs=[];raw_pairs=[];optimal=[];checks=Counter();pd=[]
    catalog = {m.id:m for m in models}
    for job in sorted(completed,key=lambda j:(j['model'],j['tag'],j['kind'])):
        if job['pd']:
            item=job['pd'];pd.append(item)
            for mode,record in item['modes'].items():
                placement=record['placement'];occupied=set()
                for phase in ('prefill','decode'):
                    assert placement[phase]
                    for replica in placement[phase]:
                        w=replica['wafer'];coords=replica['rank_coordinates']
                        assert 0<=w<item['wafer_budget']
                        assert len(coords)==math.prod(replica['shape'])
                        assert len(set(map(tuple,coords)))==len(coords)
                        for c in coords:
                            assert tuple(c) in hw.coords
                            assert (w,*c) not in occupied
                            occupied.add((w,*c))
                metrics=record['metrics']
                assert metrics['TTFT_service_s']<=settings['serving']['ttft_limits_s'][item['tag']]
                assert metrics['TPOT_worst_context_s']<=settings['serving']['tpot_limit_s']
                assert math.isclose(metrics['admitted_requests_s'], settings['serving']['capacity_headroom']*min(
                    metrics[k] for k in ('prefill_capacity_requests_s','decode_capacity_requests_s','KV_capacity_requests_s')))
                checks['joint_PD_budget_geometry_SLO_capacity']+=1
            assert item['modes']['W']['metrics']['admitted_requests_s']+1e-9>=item['modes']['base']['metrics']['admitted_requests_s']
        for relative in job['cases']:
            directory=output/relative;summary=json.loads((directory/'summary.json').read_text())
            tops=json.loads((directory/'topologies.json').read_text())['topologies']
            representatives=json.loads((directory/'gemm_submesh_pairs.json').read_text())['pairs']
            full=json.loads((directory/'deployment_gemm_submesh_pairs.json').read_text())['pairs']
            by_mode={};expected={}
            for mode in ('base','W'):
                cfg=json.loads((directory/f'config_{mode}_star.json').read_text());by_mode[mode]=cfg
                checks.update(audit_config(cfg,hw,settings['serving']))
                limits=settings['training'] if cfg['scenario']['phase']=='training' else settings['serving']
                checks.update(audit_tp_constraints(cfg,limits,tops))
                sc=cfg['scenario'];pa=cfg['parallelism'];shape=pa['logical_instance_shape']
                assert shape[0]<=hw.die_rows and shape[1]<=hw.die_cols
                assert pa['PP']<=summary['wafer_budget']
                assert all(s['peak_HBM_bytes_per_die']<=hw.usable_hbm_bytes_per_die+1 for s in cfg['stages'])
                audit_weight_padding(cfg,catalog[cfg['model']],tops,checks)
                if sc['phase']!='training':
                    m=catalog[cfg['model']]
                    width=m.kv_rank+m.rope_dim if m.mla else 2*m.kv_heads*m.head_dim
                    context=sc['context_length'] if sc['phase']=='decode' else sc['sequence_length']
                    for stage in cfg['stages']:
                        expected_kv=sum(2*context*math.ceil(sc['global_batch']/l['cache_rows'])*math.ceil(width/l['cache_cols'])
                                        for l in stage['global_sigma_assignment'])
                        assert math.isclose(stage['saved_activations_or_KV_bytes_per_die'],expected_kv,abs_tol=1)
                    checks['resident_KV_configs']+=1
                if sc['phase']=='training':
                    assert sc['global_batch']==settings['training']['global_batch']
                    assert pa['micro_batches']*sc['micro_batch']*pa['DP']==sc['global_batch']
                count=sum(k['multiplicity'] for s in cfg['stages'] for l in s['global_sigma_assignment'] for k in l['GEMMs'])
                count+=sum(k['multiplicity'] for s in cfg['stages'] for k in s['lm_head'])
                expected[mode]=count*pa['DP']*(pa['micro_batches'] if sc['phase']=='training' else 1)
                ep=sorted({(l['EP_TP']['EP'],l['EP_TP']['TP']) for s in cfg['stages'] for l in s['global_sigma_assignment'] if l['EP_TP']})
                metrics=summary['metrics'][mode]
                configs.append(dict(model=cfg['model'],scenario=directory.name,phase=sc['phase'],mode=mode,
                    sequence_length=sc['sequence_length'],context_length=sc['context_length'],batch=sc['global_batch'],
                    micro_batch=sc['micro_batch'],array_rows=shape[0],array_cols=shape[1],TP=pa['dense_TP'],
                    EP_expert_TP=json.dumps(ep),DP=pa['DP'],PP=pa['PP'],wafer_budget=summary['wafer_budget'],
                    ZeRO=pa['ZeRO'],recompute=pa['recompute'],weight_padding=cfg['weight_padding'],
                    service_or_iteration_s=cfg['objective_time_s'],training_tokens_per_s=metrics.get('tokens_per_s',''),
                    PD_requests_per_s=metrics.get('admitted_requests_s',''),max_HBM_GB_per_die=max(s['peak_HBM_bytes_per_die'] for s in cfg['stages'])/1e9,
                    file=relative+f'/config_{mode}_star.json'))
                checks['configs']+=1
            wc=by_mode['W'];sc=wc['scenario'];pa=wc['parallelism'];shape=pa['logical_instance_shape']
            assert len({(p['M'],p['N'],p['K']) for p in representatives})==len(representatives)
            assert math.isclose(sum(p['benchmark_work_share_W'] for p in representatives),1,abs_tol=1e-10)
            assert all(math.isclose(sum(p['occurrences'].get(m,0) for p in full),expected[m]) for m in ('base','W'))
            assert {p['id'] for p in full if p['occurrences'].get('W',0)}=={i for p in representatives for i in p['covered_W_pair_ids']}
            for top in tops.values():
                assert all(tuple(c) in hw.coords for c in top['rank_coordinates'])
                for i,src in enumerate(top['rank_coordinates']):
                    for j,dst in enumerate(top['rank_coordinates']):
                        path=top['all_pairs_paths'][i][j]
                        assert path[0]==src and path[-1]==dst
                        assert len(path)-1==top['all_pairs_hops'][i][j]
                        assert all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(path,path[1:]))
                checks['physical_topologies']+=1
            for values,target in ((representatives,pairs),(full,raw_pairs)):
                for p in values:
                    p['execution_kind']='distributed_batched_attention' if p['sigma'] is None else 'SPMD_GEMM'
                    p['result_directory']=relative
                    target.append(p)
            case_rows.append(dict(model=wc['model'],scenario=directory.name,phase=sc['phase'],sequence_length=sc['sequence_length'],
                context_length=sc['context_length'],global_batch=sc['global_batch'],array_rows=shape[0],array_cols=shape[1],
                array_dies=math.prod(shape),DP=pa['DP'],PP=pa['PP'],source_config=relative+'/config_W_star.json',
                representative_GEMMs=len(representatives)))
            ep=sorted({(l['EP_TP']['EP'],l['EP_TP']['TP']) for s in wc['stages'] for l in s['global_sigma_assignment'] if l['EP_TP']})
            metric=summary['metrics']['W']
            optimal.append(dict(model=wc['model'],length_tag=job['tag'],phase=sc['phase'],prompt_length=settings['lengths'][job['tag']],
                parent_mesh=f'{shape[0]}x{shape[1]}',parent_dies=math.prod(shape),dense_TP=pa['dense_TP'],
                EP_expert_TP=json.dumps(ep),batch=sc['global_batch'],micro_batch=sc['micro_batch'],DP=pa['DP'],PP=pa['PP'],
                wafer_budget=summary['wafer_budget'],prefill_replicas=metric.get('prefill_replicas',''),decode_replicas=metric.get('decode_replicas',''),
                training_tokens_per_s=metric.get('tokens_per_s',''),PD_requests_per_s=metric.get('admitted_requests_s',''),
                config=relative+'/config_W_star.json'))
            checks['cases']+=1
    _write_csv(output/'case_mesh_configs.csv',case_rows)
    _write_csv(output/'optimal_configs.csv',configs)
    _write_csv(output/'optimal_submeshes.csv',optimal)
    for name,values in (('all_gemm_submesh_pairs',pairs),('all_deployment_gemm_submesh_pairs',raw_pairs)):
        (output/(name+'.jsonl')).write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in values))
        rows=[]
        for p in values:
            directory=output/p['result_directory'];tops=json.loads((directory/'topologies.json').read_text())['topologies']
            t=tops[p['topology_id']];ep_ids=p['EP_group_topology_ids']
            rows.append(dict(model=p['model'],scenario=directory.name,phase=p['scenario']['phase'],pair_id=p['id'],name=p['name'],role=p['role'],
                M=p['M'],N=p['N'],K=p['K'],FLOPs=2*p['M']*p['N']*p['K'],TP_shape=json.dumps(t['logical_shape']),TP_dies=len(t['rank_coordinates']),
                TP_max_hops=t['max_pair_hops'],EP_shapes=json.dumps(sorted({tuple(tops[e]['logical_shape']) for e in ep_ids})),
                EP_dies=max((len(tops[e]['rank_coordinates']) for e in ep_ids),default=0),
                EP_max_hops=max((tops[e]['max_pair_hops'] for e in ep_ids),default=0),
                topology_id=p['topology_id'],EP_topology_ids=json.dumps(ep_ids),sigma=json.dumps(p['sigma']),
                source_config=p.get('source_config','full base/W trace'),result_directory=p['result_directory']))
        _write_csv(output/(name+'.csv'),rows)
    _write_csv(output/'submesh_options_per_gemm.csv',[dict(model=p['model'],scenario=Path(p['result_directory']).name,
        M=p['M'],N=p['N'],K=p['K'],submesh_options=1,topology_id=p['topology_id']) for p in pairs])
    write_json(output/'pd_deployments.json',dict(joint_service_capacity_optimized=True,queue_slo_verified=False,deployments=pd))
    write_json(output/'validation.json',dict(passed=True,input_digest=fingerprint,checks=dict(checks),representative_pairs=len(pairs),full_pairs=len(raw_pairs),simulation_invoked=False))
    write_json(output/'index.json',dict(input_digest=fingerprint,case_count=len(case_rows),completed_jobs=completed,simulation_invoked=False))
    print(f'VALIDATED {len(case_rows)} cases, {len(configs)} configs, {len(pairs)} representative GEMMs',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hardware',type=Path,required=True)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--models',nargs='+')
    parser.add_argument('--tags',nargs='+')
    parser.add_argument('--kinds',nargs='+',choices=('training','pd'),default=('training','pd'))
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--defer-consolidation',action='store_true',help='let a coordinating process consolidate after all independent jobs finish')
    args=parser.parse_args()
    settings=json.loads(args.experiment.read_text());hw=Hardware.from_dict(json.loads(args.hardware.read_text()))
    models=load_models(ROOT/settings['model_manifest_directory'])
    sources={s:hashlib.sha256(Path(__file__).with_name(s).read_bytes()).hexdigest() for s in SOURCES}
    resolved=dict(hardware=asdict(hw),experiment=settings,sources=sources,models=[asdict(m) for m in models])
    fingerprint=digest(resolved);output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    if (output/'resolved_inputs.json').exists():
        old=json.loads((output/'resolved_inputs.json').read_text())
        if old['input_digest']!=fingerprint:
            raise ValueError('Output belongs to different source/inputs; use a new output directory')
    write_json(output/'resolved_inputs.json',dict(input_digest=fingerprint,**resolved))
    write_json(output/'model_catalog.json',[asdict(m) for m in models])
    jobs=[(m,hw,settings,tag,length,kind,output,fingerprint,args.resume) for m in models
          if not args.models or m.id in args.models for tag,length in settings['lengths'].items()
          if not args.tags or tag in args.tags for kind in args.kinds]
    with multiprocessing.Pool(args.workers,maxtasksperchild=1) as pool:
        completed=list(pool.imap_unordered(run_job,jobs))
    # Include earlier completed jobs in resume/subset runs with the same digest.
    markers=[json.loads(p.read_text()) for p in output.glob('*/*_complete.json')]
    if not args.defer_consolidation:
        consolidate(output,[m for m in markers if m['fingerprint']==fingerprint],models,hw,settings,fingerprint)


if __name__=='__main__':
    main()
