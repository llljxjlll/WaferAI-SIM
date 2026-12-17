"""One-time audited reuse of dense results across the EP-only route reversal.

Not a general resume override. It accepts exactly the recorded two source
patches, empty EP traffic in every retained kernel, and dense model manifests.
All config hashes and the original computed input digest remain recorded.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[2]
LIB=ROOT/'Mesh-Overlap-Scheduler/python'
sys.path.insert(0,str(LIB))
from deployment_space import digest
from physical_collectives import Traffic
from audit_operator_resources import audit_config
from deployment_space import Hardware


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    output=ROOT/'exps/new_exp2/res_resource_h1024'
    backup=ROOT/'exps/new_exp2/source_snapshots/before_ep_route_reverse'
    old=json.loads((backup/'resolved_inputs.json').read_text())
    current={k:v for k,v in old.items() if k!='input_digest'}
    current['sources']={name:sha(LIB/name) for name in old['sources']}
    changed={name for name in old['sources'] if old['sources'][name]!=current['sources'][name]}
    assert changed=={'deployment_dp.py','physical_collectives.py'},changed
    for name in changed:assert sha(backup/name)==old['sources'][name]
    before=(backup/'deployment_dp.py').read_text()
    expected=before.replace('attached_a2a=attached_a2a if parameter else Traffic(),',
                            'attached_a2a=attached_a2a.reversed() if parameter else Traffic(),')
    expected=expected.replace("weight_padding,parameter_alignment=parameter_alignment,attached_a2a=attached_a2a,a2a_direction='output')",
                              "weight_padding,parameter_alignment=parameter_alignment,attached_a2a=attached_a2a.reversed(),a2a_direction='output')")
    assert expected==(LIB/'deployment_dp.py').read_text()
    before=(backup/'physical_collectives.py').read_text()
    addition='''    def reversed(self):
        """Combine/gradient reverses the same physical flow, not a new XY route."""
        return Traffic(tuple(sorted(((b,a),v) for (a,b),v in self.links)),
                       self.endpoints,
                       tuple((d,tuple(sorted((b,a,v) for a,b,v in flows))) for d,flows in self.transit),
                       self.max_hops,self.startups)

'''
    assert before.replace('    @property\n    def max_endpoint_bytes',addition+'    @property\n    def max_endpoint_bytes')==(LIB/'physical_collectives.py').read_text()
    assert Traffic().reversed()==Traffic()
    models={m['id']:m for m in old['models']};hw=Hardware.from_dict(old['hardware'])
    retained=[];config_hashes={}
    for path in sorted(output.glob('*/*_complete.json')):
        job=json.loads(path.read_text())
        assert job['fingerprint']==old['input_digest']
        assert models[job['model']]['experts']==0,'Only zero-expert model jobs may be reused'
        for relative in job['cases']:
            for mode in ('base','W'):
                cp=output/relative/f'config_{mode}_star.json';cfg=json.loads(cp.read_text())
                for stage in cfg['stages']:
                    for layer in stage['global_sigma_assignment']:
                        assert layer['kind']!='moe' and not layer['EP_TP']
                    for kernels in [stage['lm_head'],*(l['GEMMs'] for l in stage['global_sigma_assignment'])]:
                        for k in kernels:
                            for r in k['resource_audit_per_matrix'].values():
                                assert r is None or not r['attached_a2a']
                audit_config(cfg,hw,old['experiment']['serving'])
                config_hashes[str(cp.relative_to(output))]=sha(cp)
        retained.append((path,job))
    assert len(retained)==16,len(retained)
    fingerprint=digest(current)
    manifest=dict(reason='Only nonempty EP flow reversal changed; every retained job has zero experts and no attached EP. Traffic().reversed()==Traffic(), so all dense cost arguments, DP states, objective values and configurations are identical under the two sources.',
        old_input_digest=old['input_digest'],new_input_digest=fingerprint,
        changed_sources=sorted(changed),source_patch_directory=str(backup.relative_to(ROOT)),
        retained_config_sha256=config_hashes,retained_jobs=[str(p.relative_to(output)) for p,_ in retained],
        validation='exact source patch check; zero-expert model and no-EP kernel checks; all per-GEMM physical/HBM audits rerun',
        no_MoE_reuse=True)
    mp=output/'dense_ep_route_compatibility.json';mp.write_text(json.dumps(manifest,indent=2)+'\n')
    for path,job in retained:
        job['computed_input_digest']=job['fingerprint'];job['fingerprint']=fingerprint
        job['compatible_source_reuse_manifest']=mp.name
        job['compatible_source_reuse_manifest_sha256']=sha(mp)
        path.write_text(json.dumps(job,indent=2)+'\n')
    (output/'resolved_inputs.json').write_text(json.dumps(dict(input_digest=fingerprint,**current),indent=2)+'\n')
    for name in ('mixtral_8x7b','deepseek_v3'):
        p=output/name
        if p.exists():
            destination=Path('/tmp/exp2_moe_before_ep_reverse')/name
            destination.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(p),str(destination))
    (output/'run.log').rename(output/'run_before_ep_reverse.log')
    print('Verified and retained',len(retained),'dense jobs;',len(config_hashes),'unchanged config hashes; new digest',fingerprint)

if __name__=='__main__':main()
