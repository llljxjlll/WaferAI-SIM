"""Rebuild all TP>=2 deployments, E2E metrics, figures, reports and checks."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
LIB=ROOT/'Mesh-Overlap-Scheduler/python'
sys.path.insert(0,str(LIB))
from deployment_space import Hardware,load_models,digest
import run_realistic_deployment as runner


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'exps/new_exp2/res_resource_h1024_tp2')
    p.add_argument('--pd-workers',type=int,default=4)
    p.add_argument('--training-workers',type=int,default=8)
    a=p.parse_args();output=a.output.resolve();output.mkdir(parents=True,exist_ok=True)
    hardware=ROOT/'exps/new_exp2/configs/hardware_h1024.json'
    experiment=ROOT/'exps/new_exp2/configs/experiment_tp2.json'
    settings=json.loads(experiment.read_text());hw=Hardware.from_dict(json.loads(hardware.read_text()))
    assert all(settings[k]['min_tp_degree']>=2 and settings[k]['min_expert_tp_degree']>=2 for k in ('training','serving'))
    models=load_models(ROOT/settings['model_manifest_directory'])
    sources={name:sha(LIB/name) for name in runner.SOURCES}
    resolved=dict(hardware=asdict(hw),experiment=settings,sources=sources,models=[asdict(m) for m in models])
    fingerprint=digest(resolved)
    ip=output/'resolved_inputs.json'
    if ip.exists() and json.loads(ip.read_text())['input_digest']!=fingerprint:
        raise ValueError('TP2 output has different source/inputs; use another directory')
    runner.write_json(ip,dict(input_digest=fingerprint,**resolved))
    runner.write_json(output/'model_catalog.json',[asdict(m) for m in models])
    execution=dict(input_digest=fingerprint,driver_sha256=sha(Path(__file__)),
                   training_orchestrator_sha256=sha(LIB/'run_parallel_training.py'),
                   pd_workers=a.pd_workers,training_workers=a.training_workers,status='searching')
    runner.write_json(output/'rebuild_execution.json',execution)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    common=['--hardware',str(hardware),'--experiment',str(experiment),'--output',str(output)]
    commands=[('pd',[sys.executable,str(LIB/'run_realistic_deployment.py'),*common,
                    '--workers',str(a.pd_workers),'--kinds','pd','--resume','--defer-consolidation']),
              ('training',[sys.executable,str(LIB/'run_parallel_training.py'),*common,
                    '--workers',str(a.training_workers),'--defer-consolidation'])]
    processes=[];started=time.monotonic()
    for name,command in commands:
        stream=(output/f'{name}_search.log').open('w')
        proc=subprocess.Popen(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
        processes.append((name,proc,stream));print('START',name,'PID',proc.pid,flush=True)
    last=None
    while any(proc.poll() is None for _,proc,_ in processes):
        counts=(len(list(output.glob('*/*_complete.json'))),len(list((output/'training_micro_cache').glob('*.json'))))
        if counts!=last:
            print(f'PROGRESS jobs={counts[0]}/24 micro={counts[1]}/72 elapsed={time.monotonic()-started:.0f}s',flush=True);last=counts
        time.sleep(5)
    for name,proc,stream in processes:
        stream.close()
        if proc.returncode!=0:raise RuntimeError(f'{name} search failed with exit {proc.returncode}; see {name}_search.log')
    assert all(sha(LIB/name)==value for name,value in sources.items()),'model sources changed during run'
    jobs=[json.loads(path.read_text()) for path in output.glob('*/*_complete.json')]
    assert len(jobs)==24 and all(job['fingerprint']==fingerprint for job in jobs)
    print('CONSOLIDATING all 24 fresh TP>=2 jobs',flush=True)
    runner.consolidate(output,jobs,models,hw,settings,fingerprint)
    e2e=ROOT/'exps/new_exp2/exp2'
    with (output/'e2e_run.log').open('w') as stream:
        subprocess.run([sys.executable,str(e2e/'run_experiment.py'),'--deployments',str(output)],cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print('E2E figures and report generated',flush=True)
    tests=[('exp1_compatibility',[sys.executable,'-m','unittest','discover','-s',str(ROOT/'exps/new_exp1/operator_overlap/tests'),'-v']),
           ('e2e',[sys.executable,'-m','unittest','discover','-s',str(e2e/'tests'),'-v'])]
    logs=[Path('/tmp/exp2_tp2_scheduler_tests.log')]
    for name,command in tests:
        path=output/(name+'_tests.log')
        with path.open('w') as stream:subprocess.run(command,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
        logs.append(path)
    (e2e/'results/unit_tests.log').write_text('\n\n'.join(str(path)+'\n'+path.read_text() for path in logs))
    for relative in ('validation.json','results/validation.json'):
        target=output/relative if not relative.startswith('results/') else e2e/relative
        assert json.loads(target.read_text())['passed']
    execution.update(status='complete',wall_time_s=time.monotonic()-started)
    runner.write_json(output/'rebuild_execution.json',execution)
    print('COMPLETE: 36 cases, 72 TP>=2 configs, 24 E2E comparisons; all checks passed',flush=True)

if __name__=='__main__':main()
