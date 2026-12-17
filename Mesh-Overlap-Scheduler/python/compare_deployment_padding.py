"""Compare complete no-padding/padding analytical runs without simulation."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter,defaultdict
from pathlib import Path


def write_csv(path,rows):
    if not rows:return
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def compare(previous: Path, current: Path, expected_cases: int = 48):
    old_inputs=json.loads((previous/'resolved_inputs.json').read_text())
    new_inputs=json.loads((current/'resolved_inputs.json').read_text())
    assert old_inputs['hardware']==new_inputs['hardware']
    assert old_inputs['model_manifest_digests']==new_inputs['model_manifest_digests']
    assert old_inputs['experiment']['scenarios']==new_inputs['experiment']['scenarios']
    domains=[{k:v for k,v in d['domain'].items() if k!='weight_padding'} for d in (old_inputs,new_inputs)]
    assert domains[0]==domains[1]
    old_index=json.loads((previous/'index.json').read_text())['results']
    new_index=json.loads((current/'index.json').read_text())['results']
    before={(r['model'],r['scenario']):r for r in old_index}
    after={(r['model'],r['scenario']):r for r in new_index}
    assert set(before)==set(after) and len(after)==expected_cases
    rows=[];selected=Counter()
    for key in sorted(after):
        for mode in ('base','W'):
            old=json.loads((previous/before[key]['result_directory']/f'config_{mode}_star.json').read_text())
            new=json.loads((current/after[key]['result_directory']/f'config_{mode}_star.json').read_text())
            a,b=old['parallelism'],new['parallelism']
            assert new['objective_time_s']<=old['objective_time_s']+max(1e-10,old['objective_time_s']*1e-9),(key,mode)
            selected['padded_configs' if new['weight_padding'] else 'exact_configs']+=1
            selected['changed_TP']+=a['dense_TP']!=b['dense_TP']
            selected['changed_PP']+=a['PP']!=b['PP']
            selected['changed_DP']+=a['DP']!=b['DP']
            rows.append({'model':key[0],'scenario':key[1],'phase':new['scenario']['phase'],'mode':mode,
                         'old_TP':a['dense_TP'],'new_TP':b['dense_TP'],
                         'old_DP':a['DP'],'new_DP':b['DP'],'old_PP':a['PP'],'new_PP':b['PP'],
                         'new_weight_padding':new['weight_padding'],
                         'old_time_s':old['objective_time_s'],'new_time_s':new['objective_time_s'],
                         'old_over_new_time':old['objective_time_s']/new['objective_time_s'],
                         'old_peak_HBM_GB_per_die':max(s['peak_HBM_bytes_per_die'] for s in old['stages'])/1e9,
                         'new_peak_HBM_GB_per_die':max(s['peak_HBM_bytes_per_die'] for s in new['stages'])/1e9,
                         'new_config':str(Path(after[key]['result_directory'])/f'config_{mode}_star.json')})
    write_csv(current/'padding_comparison.csv',rows)
    pair_runs=[]
    for root in (previous,current):
        with (root/'all_gemm_submesh_pairs.csv').open(encoding='utf-8-sig') as stream:
            pair_runs.append(list(csv.DictReader(stream)))
    buckets=[]
    for pairs in pair_runs:
        counts=Counter();identities=defaultdict(set)
        for pair in pairs:
            for key in ((pair['model'],pair['phase'],int(pair['submesh_dies'])),
                        ('ALL','ALL',int(pair['submesh_dies']))):
                counts[key]+=1
                identities[key].add((pair['model'],pair['phase'],pair['pair_id']))
        buckets.append((counts,identities))
    distributions=[]
    for model,phase,dies in sorted(set(buckets[0][0])|set(buckets[1][0])):
        key=model,phase,dies
        distributions.append({'model':model,'phase':phase,'submesh_dies':dies,
                              'old_records':buckets[0][0][key],'new_records':buckets[1][0][key],
                              'old_unique_model_phase_pairs':len(buckets[0][1][key]),
                              'new_unique_model_phase_pairs':len(buckets[1][1][key])})
    write_csv(current/'padding_submesh_distribution.csv',distributions)
    counts=[]
    for model in sorted({p['model'] for p in pair_runs[1]}):
        for phase in ('training','prefill','decode','inference'):
            pairs=[p for p in pair_runs[1] if p['model']==model and
                   (p['phase']==phase or phase=='inference' and p['phase'] in ('prefill','decode'))]
            counts.append({'model':model,'phase':phase,'scenario_pair_records':len(pairs),
                           'unique_pairs':len({p['pair_id'] for p in pairs}),
                           'unique_valid_MNK':len({(p['M'],p['N'],p['K']) for p in pairs}),
                           'unique_padded_MNK':len({(p['padded_M'],p['padded_N'],p['padded_K']) for p in pairs})})
    write_csv(current/'gemm_counts.csv',counts)
    report={'cases':len(after),'independently_optimized_configs':len(rows),
            'all_original_objective_upper_bounds_preserved':True,
            'simulation_invoked':False,**dict(selected),
            'old_submesh_record_histogram':dict(Counter(int(p['submesh_dies']) for p in pair_runs[0])),
            'new_submesh_record_histogram':dict(Counter(int(p['submesh_dies']) for p in pair_runs[1])),
            'old_pair_records':len(pair_runs[0]),'new_pair_records':len(pair_runs[1])}
    (current/'padding_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',type=Path,default=Path('exps/new_exp1/res_no_weight_padding'))
    parser.add_argument('--current',type=Path,default=Path('exps/new_exp1/res'))
    parser.add_argument('--expected-cases',type=int,default=48)
    args=parser.parse_args()
    print(json.dumps(compare(args.previous,args.current,args.expected_cases),ensure_ascii=False,indent=2))
