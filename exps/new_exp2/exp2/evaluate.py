"""Evaluate complete base/W deployments and joint PD throughput, analytically.

This consumes saved config_base*/config_W* without another placement search,
without historical exp1 speedup proxies, and without simulator invocation.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

from deployment_inputs import DeploymentCatalog,ROOT,REPO,legacy_parameters,sha256
from gemm_metrics import compare_gemms

SCHEDULER=REPO/'Mesh-Overlap-Scheduler/python'
if str(SCHEDULER) not in sys.path:
    sys.path.insert(0,str(SCHEDULER))
from deployment_space import Hardware,Group
from realistic_deployment import Placement,kv_transport,cache_bytes_per_token
from audit_operator_resources import audit_config as audit_operator_config, audit_tp_constraints
from deployment_space import load_models
from prefill_independent import same_instance_point
from overlap_bound import training_bound,joint_pd_bound,ideal_stage_times

MODEL_ORDER=('llama2_7b','llama3_8b','gpt3_175b','llama3_1_405b','mixtral_8x7b','deepseek_v3')
DISPLAY={'llama2_7b':'LLaMA2-7B','llama3_8b':'LLaMA3-8B','gpt3_175b':'GPT3-175B',
         'llama3_1_405b':'LLaMA3.1-405B','mixtral_8x7b':'Mixtral-8x7B','deepseek_v3':'DeepSeek-V3'}


def close(actual,expected,description):
    if not math.isclose(actual,expected,rel_tol=2e-10,abs_tol=1e-12):
        raise ValueError(f'{description}: {actual} != {expected}')


def validate_capacity(config,hw):
    p=config['parallelism'];shape=p['logical_instance_shape']
    if not (1<=shape[0]<=hw.die_rows and 1<=shape[1]<=hw.die_cols and math.prod(shape)==p['dense_TP']):
        raise ValueError('invalid physical instance rectangle')
    if p['PP']>config['wafer_budget']:
        raise ValueError('PP exceeds reserved wafer budget')
    if len(config['stages'])!=p['PP']:
        raise ValueError('PP stage count differs')
    ranges=[s['layer_range'] for s in config['stages']]
    if ranges[0][0]!=0 or any(a[1]!=b[0] for a,b in zip(ranges,ranges[1:])):
        raise ValueError('PP cuts must be contiguous')
    for stage in config['stages']:
        if stage['peak_HBM_bytes_per_die']>hw.usable_hbm_bytes_per_die+1:
            raise ValueError('source deployment exceeds HBM')
        close(stage['peak_HBM_bytes_per_die'],sum(stage[k] for k in (
            'weight_and_training_state_bytes_per_die','saved_activations_or_KV_bytes_per_die','transient_bytes_per_die')),'stage HBM components')
    return dict(capacity_status='capacity_feasible',max_HBM_GB_per_die=max(s['peak_HBM_bytes_per_die'] for s in config['stages'])/1e9,
                usable_HBM_GB_per_die=hw.usable_hbm_bytes_per_die/1e9)


def training_performance(config):
    s=config['scenario'];p=config['parallelism'];stages=config['stages']
    if s['phase']!='training': raise ValueError('training config required')
    if p['DP']*p['micro_batches']*s['micro_batch']!=s['global_batch']:
        raise ValueError('training global batch differs from DP/microbatch recipe')
    bottleneck=max(stage['stage_time_s'] for stage in stages)
    tail=max(stage['exposed_DP_and_optimizer_s'] for stage in stages)
    seconds=(p['micro_batches']+p['PP']-1)*bottleneck+tail
    close(seconds,config['objective_time_s'],'training iteration replay')
    tokens=s['global_batch']*s['sequence_length']
    rate=tokens/seconds
    close(rate,config['tokens_per_s'],'training tokens/s')
    return dict(iteration_s=seconds,tokens_per_s=rate,tokens_per_iteration=tokens,
                bottleneck_stage_s=bottleneck,exposed_DP_optimizer_s=tail,
                micro_batches=p['micro_batches'],pipeline_bubble_micro_steps=p['PP']-1)


def placement_from_config(config):
    fleet=config['placement']['fleet']
    phases={}
    for phase in ('prefill','decode'):
        phases[phase]=tuple((r['wafer'],Group(tuple(map(tuple,r['rank_coordinates'])),tuple(r['shape']))) for r in fleet[phase])
    return Placement(phases['prefill'],phases['decode'])


def validate_fleet(placement,hw,budget):
    occupied=set()
    for phase in (placement.prefill,placement.decode):
        if not phase: raise ValueError('both P/D must have at least one replica')
        if len({g.logical_shape for _,g in phase})!=1:
            raise ValueError('phase fleet must use one instance shape')
        for wafer,g in phase:
            if not 0<=wafer<budget: raise ValueError('wafer budget exceeded')
            if not set(g.coords)<=set(hw.coords): raise ValueError('placement has unavailable dies')
            rows=sorted({c[0] for c in g.coords});cols=sorted({c[1] for c in g.coords})
            if rows!=list(range(rows[0],rows[-1]+1)) or cols!=list(range(cols[0],cols[-1]+1)) or len(rows)*len(cols)!=g.size:
                raise ValueError('fleet instance must be a physical rectangle')
            for c in g.coords:
                identity=(wafer,*c)
                if identity in occupied: raise ValueError('P/D replica footprints overlap')
                occupied.add(identity)
    return len(occupied)


def joint_pd_performance(prefill,decode,hw,serving,model):
    if prefill['mode']!=decode['mode']:
        raise ValueError('P and D must come from the same independently optimized mode')
    ps,ds=prefill['scenario'],decode['scenario']
    if ps['phase']!='prefill' or ds['phase']!='decode' or ps['tag']!=ds['tag']:
        raise ValueError('P/D phase or length class mismatch')
    if prefill['placement']['fleet']!=decode['placement']['fleet']:
        raise ValueError('P/D do not describe a common joint deployment')
    if prefill['wafer_budget']!=decode['wafer_budget']:
        raise ValueError('P/D resource budgets differ')
    placement=placement_from_config(prefill)
    occupied=validate_fleet(placement,hw,prefill['wafer_budget'])
    prompt=ps['sequence_length'];outputs=serving['output_tokens'];steps=outputs-1
    if steps<1: raise ValueError('this experiment requires at least two output tokens')
    if ds['context_length']!=prompt+steps:
        raise ValueError('decode must use the complete generation worst context')
    pc=sum(s['stage_time_s'] for s in prefill['stages'])
    dc=sum(s['stage_time_s'] for s in decode['stages'])
    close(pc,prefill['objective_time_s'],'prefill instance replay')
    close(dc,decode['objective_time_s'],'decode instance replay')
    np,nd=placement.counts;pb,db=ps['global_batch'],ds['global_batch']
    per_byte,startup=kv_transport(hw,placement,serving['kv_bandwidth_fraction'])
    kv_bytes=prompt*cache_bytes_per_token(model)
    p_capacity=np*pb/pc
    d_capacity=nd*db/(steps*dc)
    kv_capacity=1/(per_byte*kv_bytes)
    raw_capacity=min(p_capacity,d_capacity,kv_capacity)
    admitted=serving['capacity_headroom']*raw_capacity
    handoff=np*pb*kv_bytes*per_byte+startup
    ttft=pc+handoff
    slo=(ttft<=serving['ttft_limits_s'][ps['tag']] and dc<=serving['tpot_limit_s'])
    if not slo: raise ValueError('source joint PD violates the configured service SLO')
    old=prefill['deployment_metrics']
    for key,value in (('prefill_capacity_requests_s',p_capacity),('decode_capacity_requests_s',d_capacity),
                      ('KV_capacity_requests_s',kv_capacity),('admitted_requests_s',admitted),
                      ('TTFT_service_s',ttft),('TPOT_worst_context_s',dc)):
        close(value,old[key],f'independent PD metric reconstruction: {key}')
    request_latency=ttft+steps*dc
    capacities={'prefill':p_capacity,'decode':d_capacity,'KV':kv_capacity}
    return dict(requests_per_s=admitted,output_tokens_per_s=outputs*admitted,
        prompt_tokens_per_s=prompt*admitted,raw_capacity_requests_s=raw_capacity,
        prefill_capacity_requests_s=p_capacity,decode_capacity_requests_s=d_capacity,KV_capacity_requests_s=kv_capacity,
        prefill_instance_s=pc,decode_step_s=dc,prefill_replicas=np,decode_replicas=nd,
        prefill_batch=pb,decode_batch=db,output_tokens=outputs,decode_steps=steps,
        prompt_length=prompt,decode_context_length=ds['context_length'],KV_bytes_per_request=kv_bytes,
        KV_handoff_s=handoff,TTFT_service_s=ttft,TPOT_service_s=dc,
        request_service_latency_s=request_latency,bottleneck=min(capacities,key=capacities.get),
        capacity_headroom=serving['capacity_headroom'],service_SLO_passed=slo,queue_SLO_verified=False,
        active_dies=occupied,reserved_wafers=prefill['wafer_budget'])


def parallelism(config):
    p=config['parallelism'];s=config['scenario']
    ep=sorted({(l['EP_TP']['EP'],l['EP_TP']['TP']) for st in config['stages'] for l in st['global_sigma_assignment'] if l['EP_TP']})
    return dict(parent_mesh=p['logical_instance_shape'],TP=p['dense_TP'],DP=p['DP'],PP=p['PP'],
                EP_expert_TP=ep,batch=s['global_batch'],micro_batch=s['micro_batch'],
                ZeRO=p['ZeRO'],recompute=p['recompute'],weight_padding=config['weight_padding'])


def stage_breakdown(entry,case_id):
    config=entry['config'];mode=config['mode'];key='T_base_s' if mode=='base' else 'T_W_s'
    result=[]
    for stage in config['stages']:
        layer_critical=0.0
        for layer in stage['global_sigma_assignment']:
            experts={};ordinary=0.0
            for k in layer['GEMMs']:
                if k['name'].startswith('expert_'):
                    experts[k['topology_id']]=experts.get(k['topology_id'],0)+k[key]
                else: ordinary+=k[key]
            layer_critical+=ordinary+max(experts.values(),default=0)
        head=sum(k[key] for k in stage['lm_head'])
        other=stage['stage_time_s']-layer_critical-head
        if other < -1e-9: raise ValueError('GEMM critical service exceeds whole stage')
        result.append(dict(case_id=case_id,mode=mode,stage_id=stage['stage_id'],layer_range=stage['layer_range'],
            stage_s=stage['stage_time_s'],critical_GEMM_s=layer_critical+head,
            other_exposed_s=max(0,other),DP_optimizer_tail_s=stage['exposed_DP_and_optimizer_s'],
            note='Expert TP groups execute concurrently; sum within each group and take the slowest, not the sum across all EP groups.'))
    return result


def build_results(directory=None):
    cat=DeploymentCatalog(directory) if directory is not None else DeploymentCatalog()
    settings=cat.inputs['experiment'];hw=Hardware.from_dict(cat.inputs['hardware'])
    models={m.id:m for m in load_models(REPO/settings['model_manifest_directory'])}
    training=[];inference=[];prefill_rows=[];decode_rows=[];operator_details=[];breakdowns=[];audits=[];source_manifest={}

    def attach_gemms(row,base,optimized):
        metric=compare_gemms(base,optimized)
        selected=metric.pop('selected_GEMMs')
        row.update(metric)
        if metric['baseline_unmatched'] or metric['optimized_unmatched']:
            raise ValueError('unmatched logical GEMMs; do not silently change the mean denominator')
        operator_details.extend(dict(case_id=row['case_id'],**record) for record in selected)

    def entry(model,tag,phase,mode):
        data=cat.load(model,tag,phase,mode);c=data['config']
        if c.get('operator_model_version'):
            audit_operator_config(c,hw,settings['serving'])
            limits=settings['training'] if phase=='training' else settings['serving']
            audit_tp_constraints(c,limits,data['topologies'])
        cap=validate_capacity(c,hw)
        path=str(data['path'])
        source_manifest[path]=dict(**cat.provenance(data),phase=phase,mode=mode)
        return data,cap

    def base_row(model,tag,kind):
        return dict(case_id=f'{kind}__{model}__{tag}',model=DISPLAY[model],model_id=model,length_tag=tag,
            condition=f'{tag}={settings["lengths"][tag]}',sequence_length=settings['lengths'][tag],
            estimate_source='analytical_only_mla' if model=='deepseek_v3' else 'analytical_global_sigma_deployment',
            capacity_status='capacity_feasible',simulation_invoked=False)

    for model in MODEL_ORDER:
        for tag in ('SS','LS'):
            es={};caps={}
            for mode in ('base','W'):
                es[mode],caps[mode]=entry(model,tag,'training',mode)
            b,w=es['base']['config'],es['W']['config']
            if b['scenario']['global_batch']!=w['scenario']['global_batch'] or b['wafer_budget']!=w['wafer_budget']:
                raise ValueError('training comparison requires the same recipe and budget')
            bp,wp=training_performance(b),training_performance(w)
            row=base_row(model,tag,'training')
            row.update(workload='full_training_iteration',baseline=bp,optimized=wp,
                performance_base=bp['tokens_per_s'],performance_optimized=wp['tokens_per_s'],performance_unit='valid_tokens/s',
                system_speedup=wp['tokens_per_s']/bp['tokens_per_s'],baseline_parallelism=parallelism(b),optimized_parallelism=parallelism(w),
                baseline_source=cat.provenance(es['base']),optimized_source=cat.provenance(es['W']),
                global_batch=b['scenario']['global_batch'],reserved_wafers=b['wafer_budget'],baseline_capacity=caps['base'],optimized_capacity=caps['W'])
            bound=training_bound(w,bp['tokens_per_s'])
            row.update(ideal_overlap_bound=bound,ideal_overlap_bound_speedup=bound['speedup'])
            attach_gemms(row,[b],[w]);training.append(row)
            for mode in ('base','W'):
                breakdowns+=stage_breakdown(es[mode],row['case_id'])
            audits.append(dict(case_id=row['case_id'],checks=['fixed_global_batch','same_wafer_budget','all_stages_fit_HBM','PP_recipe_reconstructed','GEMM_nodes_fully_matched']))

            entries={};profiles={};phase_caps={}
            for mode in ('base','W'):
                for phase in ('prefill','decode'):
                    entries[mode,phase],phase_caps[mode,phase]=entry(model,tag,phase,mode)
                profiles[mode]=joint_pd_performance(entries[mode,'prefill']['config'],entries[mode,'decode']['config'],hw,settings['serving'],models[model])
            if profiles['base']['reserved_wafers']!=profiles['W']['reserved_wafers']:
                raise ValueError('PD comparisons require a common total resource budget')
            bp,wp=profiles['base'],profiles['W']
            row=base_row(model,tag,'inference')
            row.update(workload='joint_PD_prefill_plus_complete_decode',baseline=bp,optimized=wp,
                performance_base=bp['output_tokens_per_s'],performance_optimized=wp['output_tokens_per_s'],performance_unit='generated_tokens/s',
                system_speedup=wp['output_tokens_per_s']/bp['output_tokens_per_s'],
                reserved_wafers=bp['reserved_wafers'],output_tokens=wp['output_tokens'],
                baseline_sources={phase:cat.provenance(entries['base',phase]) for phase in ('prefill','decode')},
                optimized_sources={phase:cat.provenance(entries['W',phase]) for phase in ('prefill','decode')},
                baseline_parallelism={phase:parallelism(entries['base',phase]['config']) for phase in ('prefill','decode')},
                optimized_parallelism={phase:parallelism(entries['W',phase]['config']) for phase in ('prefill','decode')},
                throughput_formula='output_tokens * capacity_headroom * min(nP*bP/Tprefill, nD*bD/((output_tokens-1)*Tdecode), KV_bytes_per_second/KV_bytes_per_request)',
                queue_SLO_verified=False)
            pd_bound=joint_pd_bound(entries['W','prefill']['config'],entries['W','decode']['config'],wp,bp,settings['serving']['capacity_headroom'])
            row.update(ideal_overlap_bound=pd_bound,ideal_overlap_bound_speedup=pd_bound['speedup'])
            attach_gemms(row,[entries['base',phase]['config'] for phase in ('prefill','decode')],
                         [entries['W',phase]['config'] for phase in ('prefill','decode')])
            inference.append(row)
            # Prefill figure: same instance (mesh, batch) for both modes, at the
            # prefill instance W actually deploys; base's own point is a check.
            at_w=same_instance_point(models[model],hw,settings['serving'],entries['W','prefill']['config'])
            at_b=same_instance_point(models[model],hw,settings['serving'],entries['base','prefill']['config'])
            phase_row=base_row(model,tag,'prefill')
            phase_row.update(workload='prefill_same_instance_capacity',
                performance_base=at_w['prompt_tokens_per_s_base'],performance_optimized=at_w['prompt_tokens_per_s_W'],
                performance_unit='prompt_tokens/s per prefill instance',system_speedup=at_w['speedup'],
                same_instance_at_W_point=at_w,same_instance_at_base_point=at_b,
                ideal_overlap_bound_speedup=at_w['T_base_s']/sum(ideal_stage_times(entries['W','prefill']['config'])),
                joint_PD_prefill_capacity_ratio=wp['prefill_capacity_requests_s']/bp['prefill_capacity_requests_s'],
                baseline_parallelism=parallelism(entries['base','prefill']['config']),optimized_parallelism=parallelism(entries['W','prefill']['config']),
                baseline_source=cat.provenance(entries['base','prefill']),optimized_source=cat.provenance(entries['W','prefill']),
                note='Independent of joint PD selection: base and W re-solved with the deployment instance solver at the same mesh shape and batch (W joint prefill instance). GEMM comparisons are not attached because the re-solved base is not a saved config.')
            prefill_rows.append(phase_row)
            for mode in ('base','W'):
                breakdowns+=stage_breakdown(entries[mode,'prefill'],phase_row['case_id'])
            for phase,target in (('decode',decode_rows),):
                phase_row=base_row(model,tag,phase)
                name='prefill_capacity_requests_s' if phase=='prefill' else 'decode_capacity_requests_s'
                phase_row.update(workload=phase+'_capacity_component',performance_base=bp[name],performance_optimized=wp[name],
                    performance_unit='complete_request_equivalents/s',system_speedup=wp[name]/bp[name],
                    baseline_parallelism=parallelism(entries['base',phase]['config']),optimized_parallelism=parallelism(entries['W',phase]['config']),
                    baseline_source=cat.provenance(entries['base',phase]),optimized_source=cat.provenance(entries['W',phase]),
                    ideal_overlap_bound_speedup=pd_bound['decode_capacity_speedup'],
                    note='Component capacity only; main inference figure uses the complete joint PD bottleneck, including KV.')
                attach_gemms(phase_row,[entries['base',phase]['config']],[entries['W',phase]['config']]);target.append(phase_row)
                for mode in ('base','W'):
                    breakdowns+=stage_breakdown(entries[mode,phase],phase_row['case_id'])
            audits.append(dict(case_id=row['case_id'],checks=['same_joint_wafer_budget','P_D_no_overlap','P_D_source_agreement',
                'all_instances_fit_HBM','full_generation_decode_steps','prefill_decode_KV_bottleneck_included','service_SLO_reconstructed','GEMM_nodes_fully_matched']))
    provenance=dict(schema_version='new_exp2.e2e_inputs.v1',deployment_directory=str(cat.directory),
        deployment_index_sha256=sha256(cat.index_path),deployment_input_digest=cat.inputs['input_digest'],
        hardware=asdict(hw),experiment=settings,source_configs=sorted(source_manifest.values(),key=lambda r:r['path']),
        legacy_parameters=legacy_parameters(),parameter_policy='Use current config_* complete recipes and deployments, as explicitly selected by user; preserve six models and original paired-bar/dual-line figure form.',
        source_files={name:sha256(ROOT/name) for name in ('deployment_inputs.py','gemm_metrics.py','evaluate.py','run_experiment.py','plot_results.py','write_report.py')},
        simulator_invoked=False,estimate_source='analytical_deployment_costs; independent reconstruction of complete iteration and PD throughput from saved stages and placement',
        limitations=['shape-derived aggregate NoC/DTE/SRAM replay with exposed initial-shard HBM; no measured execution validation','worst-context constant decode service, not token-by-token execution',
            'steady-state capacity proxy with configured headroom; no queue/tail-SLO validation',
            'independently optimized batches/meshes differ; GEMM means use FLOP/s ratios and include these changes',
            'unweighted GEMM mean is descriptive, not an Amdahl prediction'])
    compatibility=cat.directory/'dense_ep_route_compatibility.json'
    if compatibility.exists():
        reuse=json.loads(compatibility.read_text())
        if reuse['new_input_digest']!=cat.inputs['input_digest']:
            raise ValueError('dense compatibility manifest belongs to another source/input digest')
        provenance['compatible_dense_reuse']=dict(path=str(compatibility),sha256=sha256(compatibility),
            original_computed_input_digest=reuse['old_input_digest'],
            retained_jobs=len(reuse['retained_jobs']),reason=reuse['reason'])
    parallel=cat.directory/'parallel_training_execution.json'
    if parallel.exists():
        execution=json.loads(parallel.read_text())
        if execution['input_digest']!=cat.inputs['input_digest']:
            raise ValueError('parallel execution belongs to another input digest')
        provenance['parallel_training_execution']=dict(path=str(parallel),sha256=sha256(parallel),**execution)
    recovery=cat.directory/'executor_recovery.json'
    if recovery.exists():
        record=json.loads(recovery.read_text())
        if record['input_digest']!=cat.inputs['input_digest']:
            raise ValueError('executor recovery belongs to another input digest')
        provenance['executor_recovery']=dict(path=str(recovery),sha256=sha256(recovery),
            verified_micro_caches=record['verified_micro_caches'],model_sources_unchanged=record['model_sources_unchanged'])
    return dict(training=training,inference=inference,prefill=prefill_rows,decode=decode_rows,
                operator_details=operator_details,stage_breakdowns=breakdowns,validation=dict(passed=True,case_checks=audits,
                    training_cases=len(training),inference_cases=len(inference),configs_verified=len(source_manifest),
                    GEMM_comparisons=len(operator_details),simulation_invoked=False),provenance=provenance)
