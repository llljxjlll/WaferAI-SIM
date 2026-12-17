"""Plot W-derived GEMM/TP and expert-GEMM/EP-A2A pairings by phase.

Requires Matplotlib. Search/simulation modules are not imported or invoked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter,defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
PHASES=('training','prefill','decode')
MODELS={
    'llama2_7b':('LLaMA2-7B','#0072B2'),
    'llama3_8b':('LLaMA3-8B','#009E73'),
    'gpt3_175b':('GPT3-175B','#E69F00'),
    'llama3_1_405b':('LLaMA3.1-405B','#AA4499'),
    'mixtral_8x7b':('Mixtral-8×7B','#56B4E9'),
    'deepseek_v3':('DeepSeek-V3','#D55E00'),
}


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def collect_points(results: Path):
    cases_path=results/'case_mesh_configs.csv'
    pairs_path=results/'all_gemm_submesh_pairs.jsonl'
    with cases_path.open(encoding='utf-8-sig') as stream:
        cases={(r['model'],r['scenario']):r for r in csv.DictReader(stream)}
    sources={str(cases_path):hashlib.sha256(cases_path.read_bytes()).hexdigest(),
             str(pairs_path):hashlib.sha256(pairs_path.read_bytes()).hexdigest()}
    topology_cache={};records=[];seen=set();ep_without_a2a=0
    for line in pairs_path.open(encoding='utf-8'):
        pair=json.loads(line)
        directory=pair['result_directory'];model=pair['model']
        scenario=Path(directory).name;case=cases[model,scenario]
        phase=case['phase'];assert phase in PHASES and model in MODELS
        identity=(model,scenario,pair['M'],pair['N'],pair['K'])
        assert identity not in seen,'expected one representative per complete case/MNK'
        seen.add(identity)
        assert pair['source_config']=='config_W_star.json'
        assert pair['scenario_parent_array']==[int(case['array_rows']),int(case['array_cols'])]
        if directory not in topology_cache:
            path=results/directory/'topologies.json'
            topology_cache[directory]=json.loads(path.read_text())['topologies']
            sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        topologies=topology_cache[directory];topology=topologies[pair['topology_id']]
        tp_dies=len(topology['rank_coordinates'])
        flops=2*pair['M']*pair['N']*pair['K']
        assert flops>0 and 0<tp_dies<=int(case['array_dies'])
        common={'model':model,'scenario':scenario,'phase':phase,'pair_id':pair['id'],
                'operator':pair['name'],'role':pair['role'],
                'M':pair['M'],'N':pair['N'],'K':pair['K'],'flops_2MNK':flops,
                'parent_array_rows':int(case['array_rows']),'parent_array_cols':int(case['array_cols']),
                'parent_array_dies':int(case['array_dies']),
                'expert_TP_dies':tp_dies,'execution_kind':pair['execution_kind'],
                'EP_TP_nesting':pair['EP_TP_nesting'],
                'source_pair_file':str(Path(directory)/'gemm_submesh_pairs.json')}
        records.append({**common,'group_type':'TP','submesh_dies':tp_dies,
                        'logical_group_shapes':json.dumps([topology['logical_shape']]),
                        'topology_ids':json.dumps([pair['topology_id']]),
                        'max_pair_hops':topology['max_pair_hops'],
                        'has_TP_collective':pair['sigma'] is not None and tp_dies>1,
                        'EP_degree':None,'number_of_EP_groups':None})
        # An EP annotation on an attention/router/shared projection does not
        # make that GEMM an expert GEMM surrounded by dispatch/combine.
        if not pair['name'].startswith('expert_'):
            continue
        ep_ids=pair['EP_group_topology_ids']
        assert ep_ids,'expert pairing must retain its actual EP context'
        ep_sizes={len(topologies[key]['rank_coordinates']) for key in ep_ids}
        assert len(ep_sizes)==1
        ep=ep_sizes.pop()
        assert ep*tp_dies==int(case['array_dies'])
        assert len(ep_ids)==tp_dies
        if ep<=1:
            ep_without_a2a+=1
            continue
        records.append({**common,'group_type':'EP_A2A','submesh_dies':ep,
                        'logical_group_shapes':json.dumps(sorted({tuple(topologies[key]['logical_shape']) for key in ep_ids})),
                        'topology_ids':json.dumps(ep_ids),
                        'max_pair_hops':max(topologies[key]['max_pair_hops'] for key in ep_ids),
                        'has_TP_collective':False,'EP_degree':ep,'number_of_EP_groups':len(ep_ids)})
    # Identical display coordinates within one model are drawn once. Raw rows
    # below preserve all cases, matrix shapes, and group/topology references.
    merged=defaultdict(list)
    for record in records:
        merged[record['model'],record['phase'],record['group_type'],record['flops_2MNK'],record['submesh_dies']].append(record)
    points=[]
    for (model,phase,kind,flops,dies),items in sorted(merged.items()):
        points.append({'model':model,'phase':phase,'group_type':kind,
                       'flops_2MNK':flops,'submesh_dies':dies,'source_record_count':len(items),
                       'scenario_count':len({r['scenario'] for r in items}),
                       'source_pairs':json.dumps(sorted({r['scenario']+':'+r['pair_id'] for r in items})),
                       'operators':','.join(sorted({r['operator'] for r in items})),
                       'roles':','.join(sorted({r['role'] for r in items})),
                       'max_pair_hops':max(r['max_pair_hops'] for r in items)})
    meta={'case_count':len(cases),'representative_GEMMs':len(seen),
          'TP_records':sum(r['group_type']=='TP' for r in records),
          'EP_A2A_records':sum(r['group_type']=='EP_A2A' for r in records),
          'expert_records_with_EP_1_and_no_A2A':ep_without_a2a,
          'rendered_points':len(points),'source_sha256':sources,
          'x_definition':'2*M*N*K from valid/unpadded dimensions; no multiplicity/head/expert factor',
          'y_definition':'actual TP/compute-group die count for circles; EP communication-group die count for triangles',
          'EP_definition':'Only expert_* GEMMs with EP>1; each EP point is associated communication context, not another GEMM execution',
          'TP_definition':'Assigned GEMM submesh, including head/query-batched attention; has_TP_collective distinguishes actual collective-bearing GEMMs',
          'overplotting':'Identical phase/model/type/FLOPs/die-count coordinates merged; no jitter or axis offsets',
          'raw_by_phase':{phase:dict(Counter(r['group_type'] for r in records if r['phase']==phase)) for phase in PHASES},
          'points_by_phase':{phase:dict(Counter(r['group_type'] for r in points if r['phase']==phase)) for phase in PHASES},
          'EP_models':sorted({r['model'] for r in records if r['group_type']=='EP_A2A'})}
    return records,points,meta


def plot(results: Path,output: Path,shared_x: bool = False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator,LogFormatterMathtext,NullFormatter

    records,points,metadata=collect_points(results)
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'gemm_submesh_scatter_data.csv',records)
    write_csv(output/'gemm_submesh_scatter_points.csv',points)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,
                         'axes.labelsize':11,'axes.titlesize':14,
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'axes.edgecolor':'#555555','axes.linewidth':0.8})
    fig,axes=plt.subplots(1,3,figsize=(18.2,6.1),sharey=True,sharex=shared_x)
    fig.subplots_adjust(left=.058,right=.988,bottom=.215,top=.805,wspace=.105)
    y_values=sorted({0,36}|{r['submesh_dies'] for r in points})
    for axis,phase in zip(axes,PHASES):
        axis.set_xscale('log')
        for kind,marker,size,zorder in (('TP','o',45,3),('EP_A2A','^',80,4)):
            for model,(_,color) in MODELS.items():
                subset=[r for r in points if r['phase']==phase and r['model']==model and r['group_type']==kind]
                if subset:
                    axis.scatter([r['flops_2MNK'] for r in subset],[r['submesh_dies'] for r in subset],
                                 s=size,marker=marker,c=color,alpha=.70 if kind=='TP' else .90,
                                 edgecolors='white' if kind=='TP' else '#333333',
                                 linewidths=.45 if kind=='TP' else .55,zorder=zorder)
        axis.set_title(phase.capitalize(),fontweight='semibold',pad=13)
        axis.set_xlabel(r'GEMM FLOPs ($2MNK$, log scale)',labelpad=9)
        axis.set_ylim(-1.2,38.5);axis.set_yticks(y_values)
        axis.grid(axis='y',color='#D5DCE3',linewidth=.7,zorder=0)
        axis.grid(axis='x',which='major',color='#E7EBEF',linewidth=.6,zorder=0)
        axis.spines[['top','right']].set_visible(False)
        axis.xaxis.set_major_locator(LogLocator(base=10,numticks=7))
        axis.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.tick_params(axis='both',labelsize=10)
        values=[r['flops_2MNK'] for r in points if r['phase']==phase]
        axis.set_xlim(min(values)/1.9,max(values)*1.9)
    if shared_x:
        values=[r['flops_2MNK'] for r in points]
        axes[0].set_xlim(min(values)/1.9,max(values)*1.9)
    axes[0].set_ylabel('Submesh size (number of dies)',labelpad=10)
    fig.suptitle('GEMM–submesh pairings by workload',fontsize=18,fontweight='semibold',y=.985)
    model_handles=[Line2D([],[],marker='o',linestyle='none',markersize=7,
                         color=color,label=name) for name,color in MODELS.values()]
    fig.legend(handles=model_handles,loc='upper center',bbox_to_anchor=(.52,.927),
               ncol=6,frameon=False,fontsize=10.5,columnspacing=1.6,handletextpad=.4)
    group_handles=[Line2D([],[],marker='o',linestyle='none',markersize=7,
                         color='#555555',label='TP / assigned GEMM submesh'),
                   Line2D([],[],marker='^',linestyle='none',markersize=8,
                          markerfacecolor='#777777',markeredgecolor='#333333',
                          label='EP communication group (A2A, EP > 1)')]
    fig.legend(handles=group_handles,loc='lower center',bbox_to_anchor=(.52,.075),
               ncol=2,frameon=False,fontsize=10.5,columnspacing=3)
    fig.text(.52,.025,'EP points use EP-group size and the associated expert-GEMM FLOPs. '
             'Valid dimensions; no multiplicity factor; coincident points are merged.',
             ha='center',fontsize=9,color='#555555')
    for extension in ('png','pdf','svg'):
        fig.savefig(output/f'gemm_submesh_scatter.{extension}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    metadata.update({'matplotlib_version':matplotlib.__version__,'shared_x_limits':shared_x,
                     'model_colors':{model:color for model,(_,color) in MODELS.items()},
                     'markers':{'TP':'o','EP_A2A':'^'},'simulation_invoked':False,
                     'plot_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    (output/'gemm_submesh_scatter_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='source_sha256'},ensure_ascii=False,indent=2))
    return metadata


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'exps/new_exp2/res')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--shared-x',action='store_true',help='Use the same logarithmic x limits in all panels')
    args=parser.parse_args()
    plot(args.results,args.output or args.results/'figures',args.shared_x)
