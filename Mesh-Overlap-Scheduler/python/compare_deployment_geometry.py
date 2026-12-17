"""Compare the archived folded-array run with bounded physical rectangles."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def compare(previous: Path,current: Path,expected_cases: int = 48):
    old_input=json.loads((previous/'resolved_inputs.json').read_text())
    new_input=json.loads((current/'resolved_inputs.json').read_text())
    for key in ('hardware','model_manifest_digests'):
        assert old_input[key]==new_input[key]
    assert old_input['experiment']['scenarios']==new_input['experiment']['scenarios']
    hw=new_input['hardware'];rows=[]
    old={ (r['model'],r['scenario']):r for r in json.loads((previous/'index.json').read_text())['results'] }
    new={ (r['model'],r['scenario']):r for r in json.loads((current/'index.json').read_text())['results'] }
    assert set(old)==set(new) and len(new)==expected_cases
    for key in sorted(new):
        for mode in ('base','W'):
            a=json.loads((previous/old[key]['result_directory']/f'config_{mode}_star.json').read_text())
            b=json.loads((current/new[key]['result_directory']/f'config_{mode}_star.json').read_text())
            x,y=a['parallelism'],b['parallelism']
            sr,sc=x['logical_instance_shape'];tr,tc=y['logical_instance_shape']
            assert tr<=hw['die_rows'] and tc<=hw['die_cols']
            rows.append({'model':key[0],'scenario':key[1],'mode':mode,
                         'old_rows':sr,'old_cols':sc,'old_array_exceeded_axes':sr>hw['die_rows'] or sc>hw['die_cols'],
                         'new_rows':tr,'new_cols':tc,'old_TP':x['dense_TP'],'new_TP':y['dense_TP'],
                         'old_DP':x['DP'],'new_DP':y['DP'],'old_PP':x['PP'],'new_PP':y['PP'],
                         'old_time_s':a['objective_time_s'],'new_time_s':b['objective_time_s'],
                         'old_over_new_time':a['objective_time_s']/b['objective_time_s']})
    with (current/'geometry_comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with (current/'case_mesh_configs.csv').open(encoding='utf-8-sig') as stream:
        arrays=list(csv.DictReader(stream))
    assert len(arrays)==expected_cases
    assert len({(r['model'],r['scenario']) for r in arrays})==expected_cases
    with (current/'submesh_options_per_gemm.csv').open(encoding='utf-8-sig') as stream:
        selected=list(csv.DictReader(stream))
    assert all(int(r['submesh_variants'])==1 for r in selected)
    assert len({(r['model'],r['scenario'],r['M'],r['N'],r['K']) for r in selected})==len(selected)
    report={'cases':len(new),'configs':len(rows),'one_primary_array_per_complete_case':True,
            'single_submesh_per_case_GEMM':True,'representative_GEMMs':len(selected),
            'old_invalid_instance_arrays':sum(row['old_array_exceeded_axes'] for row in rows),
            'new_invalid_instance_arrays':0,
            'new_case_array_distribution':dict(Counter(f"{r['array_rows']}x{r['array_cols']}" for r in arrays)),
            'new_selected_GEMM_array_distribution':dict(Counter(f"{r['array_rows']}x{r['array_cols']}" for r in selected)),
            'comparison_note':'The geometry search domain is now narrower. Time ratios are descriptive; no monotonic improvement over invalid folded-array optima is claimed.',
            'simulation_invoked':False}
    (current/'geometry_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('exps/new_exp1/res_padding_folded'))
    parser.add_argument('--current',type=Path,default=Path('exps/new_exp1/res'))
    parser.add_argument('--expected-cases',type=int,default=48)
    args=parser.parse_args()
    print(json.dumps(compare(args.previous,args.current,args.expected_cases),ensure_ascii=False,indent=2))
