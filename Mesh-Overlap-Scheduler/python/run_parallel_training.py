"""Precompute independent micro-batch searches in parallel, merge unchanged.

The model and selection code are not replaced: after precomputation the
original search_training loop consumes the exact memoized search_deployment
results in its original order. This is an execution-only accelerator.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import pickle
import time

from deployment_space import Hardware,Scenario,load_models,digest
from deployment_search import Domain,search_deployment
import realistic_deployment as realistic
import run_realistic_deployment as runner


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def task_key(model,scenario):return model.id,scenario.tag,scenario.sequence_length,scenario.micro_batch


def compute_micro(args):
    model,hw,scenario,domain,cache,fingerprint=args
    stem=f'{model.id}_{scenario.tag}_mb{scenario.micro_batch}'
    path=cache/(stem+'.pickle');meta=path.with_suffix('.json')
    if path.exists() and meta.exists():
        record=json.loads(meta.read_text())
        if record['input_digest']==fingerprint and record['pickle_sha256']==sha(path):
            return task_key(model,scenario),path
    start=time.monotonic()
    try:
        result=search_deployment(model,scenario,hw,domain)
    except ValueError as error:
        if not str(error).startswith('no feasible deployment'):raise
        result=None
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as stream:pickle.dump((model,hw,scenario,domain,result),stream,protocol=pickle.HIGHEST_PROTOCOL)
    temp.replace(path)
    meta.write_text(json.dumps(dict(input_digest=fingerprint,pickle_sha256=sha(path),wall_time_s=time.monotonic()-start),indent=2)+'\n')
    print(f'MICRO DONE {model.id} {scenario.tag} mb={scenario.micro_batch} feasible={result is not None} wall={time.monotonic()-start:.1f}s',flush=True)
    return task_key(model,scenario),path


def merge_case(model,hw,settings,length,tag,cache_paths,output,fingerprint):
    # Only the source of already computed micro results is memoized. The
    # original search_training, tie rules, stats and run_job/export execute.
    memo={}
    for micro in settings['training']['micro_batches']:
        key=model.id,tag,length,micro
        if key in cache_paths:
            with cache_paths[key].open('rb') as stream:m,h,sc,domain,result=pickle.load(stream)
            assert m==model and h==hw
            memo[key]=(sc,domain,result)
    original=realistic.search_deployment
    def lookup(m,sc,h,domain):
        assert m==model and h==hw
        expected_sc,expected_domain,result=memo[task_key(m,sc)]
        assert expected_sc==sc and expected_domain==domain
        if result is None:raise ValueError('no feasible deployment (parallel precompute)')
        return result
    realistic.search_deployment=lookup
    try:
        completed=runner.run_job((model,hw,settings,tag,length,'training',output,fingerprint,False))
    finally:realistic.search_deployment=original
    completed['wall_time_scope']='merge/export only; per-micro search wall times are in cache JSON metadata'
    completed['execution_orchestrator']=dict(path=Path(__file__).name,sha256=sha(Path(__file__)),
        semantics='independent micro searches; original search_training merge and original run_job/export',
        micro_cache=[str(cache_paths[k].relative_to(output)) for k in memo])
    marker=output/model.id/f'training_{tag}_complete.json';runner.write_json(marker,completed)
    return completed


def run(hw,settings,models,output,workers,selected_models=None,tags=None,consolidate_results=True):
    started=time.monotonic()
    sources={name:sha(Path(runner.__file__).with_name(name)) for name in runner.SOURCES}
    resolved=dict(hardware=asdict(hw),experiment=settings,sources=sources,models=[asdict(m) for m in models])
    fingerprint=digest(resolved)
    saved=json.loads((output/'resolved_inputs.json').read_text())
    if saved['input_digest']!=fingerprint:raise ValueError('parallel training requires the identical existing source/input digest')
    cases=[];tasks=[];cache=output/'training_micro_cache';cache.mkdir(exist_ok=True)
    for m in models:
        if selected_models and m.id not in selected_models:continue
        for tag,length in settings['lengths'].items():
            if tags and tag not in tags:continue
            marker=output/m.id/f'training_{tag}_complete.json'
            if marker.exists():
                if json.loads(marker.read_text())['fingerprint']!=fingerprint:raise ValueError('marker digest mismatch')
                continue
            cases.append((m,tag,length))
            budget=settings['training']['wafer_budgets'][m.id]
            domain=realistic.training_domain(settings['training'],m.id)
            for micro in settings['training']['micro_batches']:
                if settings['training']['global_batch']%micro:continue
                scenario=Scenario('training',length,settings['training']['global_batch'],micro_batch=micro,tag=tag)
                tasks.append((m,hw,scenario,domain,cache,fingerprint))
    paths={};ready=set();completed=[]
    with multiprocessing.get_context('spawn').Pool(workers,maxtasksperchild=1) as pool:
        for key,path in pool.imap_unordered(compute_micro,tasks):
            paths[key]=path
            for m,tag,length in cases:
                ident=m.id,tag,length
                needed=[(m.id,tag,length,micro) for micro in settings['training']['micro_batches'] if settings['training']['global_batch']%micro==0]
                if ident not in ready and all(k in paths for k in needed):
                    completed.append(merge_case(m,hw,settings,length,tag,paths,output,fingerprint));ready.add(ident)
    all_cache={}
    for meta in cache.glob('*.json'):
        record=json.loads(meta.read_text());binary=meta.with_suffix('.pickle')
        if record['input_digest']==fingerprint and binary.exists() and sha(binary)==record['pickle_sha256']:
            all_cache[str(binary.relative_to(output))]=record['pickle_sha256']
    execution=dict(input_digest=fingerprint,orchestrator_sha256=sha(Path(__file__)),workers=workers,
        micro_tasks=len(tasks),merged_cases=len(completed),wall_time_s=time.monotonic()-started,selection='original realistic_deployment.search_training',
        worker_start_method='spawn',available_micro_caches=len(all_cache),cache_checksums=all_cache)
    runner.write_json(output/'parallel_training_execution.json',execution)
    markers=[json.loads(p.read_text()) for p in output.glob('*/*_complete.json')]
    if consolidate_results:
        runner.consolidate(output,[m for m in markers if m['fingerprint']==fingerprint],models,hw,settings,fingerprint)
    return execution


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hardware',type=Path,required=True);p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--models',nargs='+');p.add_argument('--tags',nargs='+')
    p.add_argument('--defer-consolidation',action='store_true');a=p.parse_args()
    hw=Hardware.from_dict(json.loads(a.hardware.read_text()));settings=json.loads(a.experiment.read_text())
    models=load_models(runner.ROOT/settings['model_manifest_directory'])
    print(json.dumps(run(hw,settings,models,a.output.resolve(),a.workers,a.models,a.tags,not a.defer_consolidation),indent=2),flush=True)

if __name__=='__main__':main()
