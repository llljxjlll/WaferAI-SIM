"""Read and verify independently optimized deployment inputs for E2E evaluation."""
from __future__ import annotations

import ast
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
DEFAULT_DEPLOYMENTS=ROOT.parent/'res_resource_h1024_tp2'
LEGACY=REPO/'exps/exp2/exp2_1'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_parameters(directory=LEGACY):
    """Read literal workload settings without importing the old runner."""
    tree=ast.parse((directory/'run_experiment.py').read_text())
    names={'TRAIN_SEQUENCE_LENGTHS','PREFILL_SEQUENCE_LENGTHS','DECODE_BATCH_SIZES',
           'REQUEST_PREFILL_SEQUENCE_LENGTH','KV_LENGTH','REQUEST_OUTPUT_TOKENS',
           'ROUTING_SKEWS','DP_OR_EP_RANKS','D_INSTANCE_COUNT','P_INSTANCE_COUNT'}
    result={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in names:
                    if isinstance(node.value,ast.Name):
                        result[target.id]=result[node.value.id]
                    else:
                        result[target.id]=ast.literal_eval(node.value)
    if result.keys()!=names:
        raise ValueError('legacy parameter schema changed')
    return result


class DeploymentCatalog:
    def __init__(self,directory=DEFAULT_DEPLOYMENTS):
        self.directory=Path(directory).resolve()
        self.index_path=self.directory/'optimal_configs.csv'
        with self.index_path.open(encoding='utf-8-sig',newline='') as stream:
            self.rows=list(csv.DictReader(stream))
        self.inputs=json.loads((self.directory/'resolved_inputs.json').read_text())
        self.by_key={}
        for row in self.rows:
            mode=row['mode'];phase=row['phase'];scenario=row['scenario']
            if mode not in ('base','W') or phase not in ('training','prefill','decode'):
                raise ValueError('unknown deployment mode/phase')
            tag=scenario.split('_')[1]
            key=row['model'],tag,phase,mode
            if key in self.by_key:
                raise ValueError(f'duplicate deployment row: {key}')
            self.by_key[key]=row
        self.models=tuple(dict.fromkeys(r['model'] for r in self.rows))

    @lru_cache(maxsize=96)
    def load(self,model,tag,phase,mode):
        row=self.by_key[model,tag,phase,mode]
        path=(self.directory/row['file']).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError('deployment input must stay inside result directory')
        expected_name=f'config_{mode}_star.json'
        if path.name!=expected_name:
            raise ValueError(f'{mode} must use its own independently optimized {expected_name}')
        config=json.loads(path.read_text())
        if (config['model']!=model or config['mode']!=mode or config['scenario']['phase']!=phase or config['scenario']['tag']!=tag):
            raise ValueError(f'config identity differs from CSV: {path}')
        p=config['parallelism'];s=config['scenario']
        comparisons={'TP':p['dense_TP'],'DP':p['DP'],'PP':p['PP'],'batch':s['global_batch'],
                     'micro_batch':s['micro_batch'],'sequence_length':s['sequence_length'],'context_length':s['context_length'],
                     'array_rows':p['logical_instance_shape'][0],'array_cols':p['logical_instance_shape'][1]}
        if any(int(row[k])!=v for k,v in comparisons.items()):
            raise ValueError(f'config parameters differ from CSV: {path}')
        if abs(float(row['service_or_iteration_s'])-config['objective_time_s'])>max(1e-12,config['objective_time_s']*1e-10):
            raise ValueError(f'config time differs from CSV: {path}')
        topology_path=path.parent/'topologies.json'
        topologies=json.loads(topology_path.read_text())['topologies']
        return dict(config=config,topologies=topologies,path=path,
                    config_sha256=sha256(path),topologies_sha256=sha256(topology_path),row=row)

    def provenance(self,entry):
        return dict(path=str(entry['path'].relative_to(REPO)) if entry['path'].is_relative_to(REPO) else str(entry['path']),
                    sha256=entry['config_sha256'],topologies_sha256=entry['topologies_sha256'],
                    config_id=entry['config']['id'])
