#!/usr/bin/env python3
"""Evaluate saved globally optimized base/W deployments and render E2E figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from deployment_inputs import ROOT,DEFAULT_DEPLOYMENTS
from evaluate import build_results


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def write_rows(stem,rows):
    write_json(stem.with_suffix('.json'),rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with stem.with_suffix('.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list,tuple)) else v for k,v in row.items()} for row in rows)


def run(deployments=DEFAULT_DEPLOYMENTS,output=ROOT/'results',figures=ROOT/'figures',plots=True):
    data=build_results(deployments);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    stems={'training':'training_e2e','inference':'inference_request_e2e',
           'prefill':'inference_prefill_e2e','decode':'inference_decode_e2e'}
    for key,name in stems.items():
        write_rows(output/name,data[key])
    details=data['operator_details']
    (output/'gemm_operator_speedups.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in details))
    with (output/'gemm_operator_speedups.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(details[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in details)
    write_rows(output/'stage_breakdowns',data['stage_breakdowns'])
    write_json(output/'validation.json',data['validation'])
    write_json(output/'resolved_inputs.json',data['provenance'])
    summary=[]
    for workload in ('training','inference'):
        for row in data[workload]:
            summary.append(dict(workload=workload,model=row['model_id'],length_tag=row['length_tag'],
                performance_unit=row['performance_unit'],baseline=row['performance_base'],optimized=row['performance_optimized'],
                system_speedup=row['system_speedup'],per_die_time_weighted_GEMM_speedup=row['time_weighted_per_die_gemm_speedup'],
                time_weighted_GEMM_speedup=row['time_weighted_gemm_speedup'],
                mean_GEMM_speedup=row['mean_gemm_speedup'],
                same_W_deployment_GEMM_overlap_speedup=row['same_W_deployment_mean_overlap_speedup'],
                GEMM_operators=row['gemm_operator_count'],reserved_wafers=row['reserved_wafers']))
    write_rows(output/'summary',summary)
    if plots:
        from plot_results import plot
        plot(output,Path(figures))
    from write_report import write_report
    report=(ROOT/'reports/experiment_report.md' if Path(output).resolve()==(ROOT/'results').resolve()
            else Path(output)/'experiment_report.md')
    write_report(output,report)
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deployments',type=Path,default=DEFAULT_DEPLOYMENTS)
    p.add_argument('--output-dir',type=Path,default=ROOT/'results')
    p.add_argument('--figures',type=Path,default=ROOT/'figures')
    p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();data=run(a.deployments,a.output_dir,a.figures,not a.no_plots)
    print(json.dumps({k:v for k,v in data['validation'].items() if k!='case_checks'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
