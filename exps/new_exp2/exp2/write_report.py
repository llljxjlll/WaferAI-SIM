"""Write a reviewable report from the completed resource-H1024 E2E artifacts."""
import json
import csv
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def write_report(results=ROOT/'results', output=ROOT/'reports/experiment_report.md'):
    results=Path(results);output=Path(output)
    provenance=json.loads((results/'resolved_inputs.json').read_text())
    hw=provenance['hardware'];rows=json.loads((results/'summary.json').read_text())
    validation=json.loads((results/'validation.json').read_text())
    training=[r for r in rows if r['workload']=='training']
    inference=[r for r in rows if r['workload']=='inference']
    settings=provenance['experiment']
    constrained=all(settings[k].get('min_tp_degree',1)>=2 and settings[k].get('min_expert_tp_degree',1)>=2 for k in ('training','serving'))
    constraint_note=('训练、prefill、decode 的 dense TP 与每个 expert TP 组均 ≥2，全部配置重新搜索。'
                     if constrained else 'TP 下限按输入实验配置执行。')
    text=['# H1024 资源重放端到端实验'+('（TP≥2）' if constrained else ''), '',constraint_note,'',
        '本轮重新搜索六模型 × SS/LS × 训练/prefill/decode 的部署，base/W 各自优化。每种训练、完整 PD 推理各 12 场景。数据来自新部署配置，未套用 exp1 的加速比。', '',
        f"硬件：每 die {hw['core_rows']*hw['core_cols']*hw['matrix_engine_pes_per_core']*hw['clock_hz']*hw['flops_per_pe_cycle']/1e12:g} TFLOP/s，{hw['core_rows']}×{hw['core_cols']} core；NoC/DTE 每 core/link {hw['noc_link_bandwidth_bytes_s']/1e9:g}/{hw['dte_bandwidth_bytes_s_per_core']/1e9:g} GB/s，SRAM 每 core {hw['sram_rw_bandwidth_bytes_s_per_core']/1e9:g} GB/s。HBM {hw['hbm_equipped_edges']*hw['hbm_stacks_per_edge']*hw['hbm_bytes_per_stack']/1024**3:g} GiB/die、{hw['hbm_equipped_edges']*hw['hbm_stacks_per_edge']*hw['hbm_bandwidth_bytes_s_per_stack']/1e12:g} TB/s/die。", '',
        '原 `../res` 和 `results_ideal_legacy/` 使用不同硬件和理想重叠公式。新旧结果不构成固定硬件的算法消融。', '',
        '## 算子与系统计费', '',
        '- HBM 初始 operand 分片读入和 output 分片写回在 GEMM 重叠区外计费一次，不假设跨 GEMM 权重缓存。',
        '- Sigma/orientation 约束权重、输入和输出拥有者；局部 shape 推导核内 m/n 数据流，再比较共享核、静态分组和 phase-switch 资源时间。',
        '- W 结合数值 mesh schedule、物理 D2D 链路及 NoC/DTE/SRAM 竞争；保留串行执行候选。base 独立选择串行映射。',
        '- expert fwd/dX/recompute 边界附着 EP dispatch/combine；TP/EP 并发路由一起累计，每 slot 预留 EP buffering，外部不重复添加 A2A。dW 不附着 EP。',
        '- attention/MLA 保留真实 per-head 形状与 streaming HBM，没有附着 collective 时两侧服务时间相同。',
        '- 完整训练步计入 pipeline bubble、DP 和 optimizer；PD 容量取 P、511 次 D、KV 的瓶颈，输出 512 token，保留 25% KV 带宽和 80% 容量余量。', '',
        '## 结果', '']
    for title,items,unit in [('训练',training,'valid tokens/s'),('完整 PD 推理',inference,'output tokens/s')]:
        text.extend([f'### {title}', '',
            f'吞吐单位：{unit}。system 是独立部署吞吐比；per-die GEMM 是按 W 服务时间加权、两侧 FLOP/s 各除以 stage 实例 die 数的比值（主图折线）；time-weighted GEMM 是未按 die 归一化的同一加权比（工作量相同时等于 ΣT_base/ΣT_W）；mean GEMM 是同一比值的不加权算术均值；controlled 固定 W 工作量、Sigma 与核映射。', '',
            '| 模型 | 长度 | base 吞吐 | W 吞吐 | system | per-die GEMM | time-weighted GEMM | mean GEMM | controlled GEMM |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|'])
        for r in items:
            text.append(f"| {r['model']} | {r['length_tag']} | {r['baseline']:.4g} | {r['optimized']:.4g} | {r['system_speedup']:.4f} | {r['per_die_time_weighted_GEMM_speedup']:.4f} | {r['time_weighted_GEMM_speedup']:.4f} | {r['mean_GEMM_speedup']:.4f} | {r['same_W_deployment_GEMM_overlap_speedup']:.4f} |")
        text.append('')
    text.extend(['## 验证与边界', '',
        f"端到端审计通过：{validation['configs_verified']} 份独立配置，{validation['training_cases']} 个训练和 {validation['inference_cases']} 个完整推理场景。逐 GEMM 检查 HBM 单次计费、串行阶段、物理路由和资源下界，配置与输入摘要保存在 `results/resolved_inputs.json`。", '',
        '外层 DP 的最优性限定于配置的 batch 菜单、矩形摆放域、布局状态和返回的算子候选。核内最小体积模板、聚合 max-min 重放和 EP 均匀切片包络均是未校准解析假设；每 core live set、逐包到达/反压及完整资源 DAG 未独立证明或仿真。', '',
        'decode 用末尾上下文的服务时间外推全部步骤；容量余量不是排队模型，未验证 p95/p99 SLO。独立部署吞吐比不受单算子固定两阶段的重叠上限约束。', '',
        '主图：[训练](../figures/training_e2e.svg)、[完整推理](../figures/inference_request_e2e.svg)。详细指标：[summary.csv](../results/summary.csv)、[stage 分解](../results/stage_breakdowns.csv)、[逐 GEMM](../results/gemm_operator_speedups.csv)。'])
    deployment=Path(provenance['deployment_directory'])
    write_deployment_report(deployment,rows)
    output.parent.mkdir(parents=True,exist_ok=True);output.write_text('\n'.join(text)+'\n')
    return output

def write_deployment_report(deployment,summary):
    with (deployment/'optimal_submeshes.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    by={(r['model'],r['length_tag'],r['phase']):r for r in rows}
    models=list(dict.fromkeys(r['model'] for r in summary))
    text=['# H1024 最优部署阵列','',
          '以下为 W 的独立最优配置；每格依次为 SS / LS。完整 base/W 比较见 [optimal_configs.csv](optimal_configs.csv)。','',
          '| 模型 | 训练 | Prefill | Decode |','|---|---|---|---|']
    for model in models:
        fields=[model]
        for phase in ('training','prefill','decode'):
            fields.append(' / '.join(by[model,tag,phase]['parent_mesh'] for tag in ('SS','LS')))
        text.append('| '+' | '.join(fields)+' |')
    text.extend(['','父阵列与 expert TP 不同。训练 batch 为 global batch；推理 batch 为每实例 batch。','',
                 '| 模型 | 长度 | 阶段 | 父阵列 | EP/expert TP | batch | micro | DP/PP | P/D 副本 | 配置 |',
                 '|---|---|---|---|---|---:|---:|---|---|---|'])
    for r in rows:
        ep=r['EP_expert_TP'] if r['EP_expert_TP']!='[]' else '—'
        replicas=r['prefill_replicas']+'/'+r['decode_replicas'] if r['prefill_replicas'] else '—'
        text.append(f"| {r['model']} | {r['length_tag']} | {r['phase']} | {r['parent_mesh']} | {ep} | {r['batch']} | {r['micro_batch']} | {r['DP']}/{r['PP']} | {replicas} | [W]({r['config']}) |")
    text.extend(['','最优性限定于当前候选、batch 菜单、布局状态和物理摆放域；聚合资源重放未经硬件校准，没有运行仿真器。'])
    (deployment/'optimal_submeshes.md').write_text('\n'.join(text)+'\n')
    audit=json.loads((deployment/'validation.json').read_text())
    readme=['# H1024 资源重放部署结果','',
            f"部署审计通过：{audit['checks']['cases']} 场景、{audit['checks']['configs']} 配置；输入摘要 `{audit['input_digest']}`。",'',
            '- [最优阵列](optimal_submeshes.md)、[base/W 配置索引](optimal_configs.csv)。',
            '- [联合 PD](pd_deployments.json)、[资源与几何审计](validation.json)、[源码和硬件](resolved_inputs.json)。',
            '- [端到端结果与主图](../exp2/README.md)。',
            '- [训练执行级并行记录](parallel_training_execution.json)。','',
            '本轮使用 1024 TFLOP/s/die 和共享的 NoC/DTE/SRAM 模型，并单独计入 HBM。旧 `../res/` 使用不同硬件和理想重叠代价；两轮吞吐差不等于算法消融收益。']
    if (deployment/'dense_ep_route_compatibility.json').exists():
        readme.append('[历史兼容复用记录](dense_ep_route_compatibility.json)。')
    if (deployment/'rebuild_execution.json').exists():
        readme.append('本轮 TP≥2，72 份配置均重新搜索；dense 与 expert 的实际 GEMM 组大小均经审计。')
    (deployment/'README.md').write_text('\n'.join(readme)+'\n')

if __name__=='__main__': print(write_report())
