> 当前默认读取 `../res_resource_h1024_tp2`。训练、prefill、decode 的 dense TP 与 expert TP 均 ≥2，实际物理 GEMM 组也逐项审计。上一轮允许 TP=1 的表、图和报告分别保存在 `results_tp1_allowed/`、`figures_tp1_allowed/`、`reports_tp1_allowed/`。本轮只改变切分可行域，继续使用 H1024 资源重放模型。

# 端到端训练与 PD 推理评估

本目录是原 `exps/exp2/exp2_1` 主端到端评估的新版本，保留六个模型及“成对性能柱 + 系统加速比折线”的图形形式。按本轮确认，负载采用当前 `../res_resource_h1024_tp2` 的完整 config_base*/config_W* 参数和部署：SS/LS=2048/32768、训练 global batch=1024、各配置自己的 micro-batch、推理各配置自己的 P/D batch 和副本数。原实验的 2304/36864、固定 B64/B512 不再作为本轮条件；旧实验文件保留。

当前主结果使用 H1024（每 die 1024 TFLOP/s），六模型、预算、batch 菜单、SS/LS 和 SLO 维持原端到端负载。旧硬件与旧理想模型结果归档为 `results_ideal_legacy/`、`figures_ideal_legacy/`、`reports_ideal_legacy/`。

优化侧逐份读取 config_W*，baseline 逐份读取独立搜索的 config_base*，入口为 [optimal_configs.csv](../res_resource_h1024_tp2/optimal_configs.csv)。CSV 索引与 JSON 的模型、阶段、长度类别、batch、TP/DP/PP、物理形状和时间必须一致。输入文件摘要及每条结果的配置来源可追溯到具体文件。

## 运行与入口

从仓库根目录运行（Python ≥3.10，标准库即可）：

```bash
python3 exps/new_exp2/exp2/run_experiment.py
python3 -m unittest discover -s exps/new_exp2/exp2/tests -v
```

`--deployments PATH` 可指定同结构的部署结果；`--output-dir PATH`、`--figures PATH` 控制输出位置。单独重画图：

```bash
python3 exps/new_exp2/exp2/plot_results.py
```

主要入口：

- [训练主图](figures/training_e2e.svg)：12 场景，性能柱为有效训练 tokens/s。
- [推理端到端主图](figures/inference_request_e2e.svg)：12 场景，性能柱为完整生成的 output tokens/s。
- [结果摘要](results/summary.csv) 与 [逐模型报告](reports/experiment_report.md)。
- [训练完整记录](results/training_e2e.json)、[推理完整记录](results/inference_request_e2e.json)。
- [Prefill 分项图](figures/inference_prefill_e2e.svg)：独立口径，柱为 base/W 在同一 prefill 实例（相同阵列与 batch）上的归一化 latency（越低越好），见下文。
- [Decode 分项图](figures/inference_decode_e2e.svg)：联合部署中 decode 侧的阶段容量。
- [逐 GEMM 加速比](results/gemm_operator_speedups.csv)：可检查每个入均值的 GEMM、角色、有效 FLOPs、服务时间、形状与 multiplicity。
- [Stage 分解](results/stage_breakdowns.csv)：关键路径 GEMM 服务、其它暴露时间及 DP/optimizer 尾部。
- [输入与源码摘要](results/resolved_inputs.json)、[审计](results/validation.json)、[测试日志](results/unit_tests.log)。

四张图由 [figure_renderer.py](figure_renderer.py) 绘制（从旧实验的 SVG 渲染函数分叉，保留布局与配色）。柱值统一除以该图的最大值，左轴为对数坐标，下限取最小归一化柱值所在的十进制刻度（训练 0.01，其余 0.001），使很短的柱也清晰可见；对数轴上柱长只表示数量级位置，柱间比例看刻度。训练、完整推理与 decode 图的柱为吞吐，prefill 图的柱为 latency。右轴实线为系统加速比（optimized/base 吞吐），灰色细虚线（带小点）为搜出的 W 切分下的理想重叠上限，见下文；GEMM 加速比不再画入图中，仍保留在 CSV 与报告；每个模型内为 SS/LS 两种条件。各模型资源预算不同，跨模型柱高不表示每 die/wafer 的效率。

## 端到端指标

训练使用 config 中完整的层切分、DP、PP、ZeRO、重计算与 Σ，按部署模型重算：

```
T_iter = (micro_batches + PP - 1) * max(stage_time)
         + max(exposed_DP_and_optimizer_tail)
training_rate = global_batch * sequence_length / T_iter
system_speedup = training_rate_W / training_rate_base
```

这里使用完整训练步。预算按模型依次为 1/1/2/4/1/6 张 wafer；配置的 pipeline bubble、DP 同步和 optimizer 尾部均计入。

推理用同一模式下联合选出的 P 与 D，验证双方 fleet 一致、物理矩形互不重叠、预算一致，以及各实例权重/KV/临时空间满足 HBM。输出长度 G=512，prefill 产生第一个 token，decode 执行 511 步，按生成末尾上下文 SS=2559、LS=33279 计算：

```
R_P  = prefill_replicas * prefill_batch / T_prefill
R_D  = decode_replicas * decode_batch / (511 * T_decode)
R_KV = effective_KV_transfer_bandwidth / KV_bytes_per_request
R_request = 0.8 * min(R_P, R_D, R_KV)
output_tokens_per_s = 512 * R_request
system_speedup = output_tokens_per_s_W / output_tokens_per_s_base
```

KV 有向链路负载、跨 wafer 网关、本地读写和同步 P 批次 handoff 使用部署搜索中的固定策略重新计算，25% 带宽预留和 80% 容量余量来自当前配置。两个阶段的 batch 与副本数分别计入，完整请求吞吐同时受 P、D 与 KV 传输限制。

结果另存 `TTFT_service_s + 511*T_decode` 的单请求服务时延估计。PD 稳态容量由阶段瓶颈决定，不能用这一个请求时延的倒数替代集群吞吐。服务时间 SLO 检查保留；不包含排队/尾延迟模型。

## 理想重叠上限（图中虚线）

固定 W 搜出的部署与切分（Sigma、方向、阵列、batch、副本、PP/DP、KV 传输都不变），只把每个 GEMM 的调度时间换成计算与该 GEMM 自身通信的完美重叠：

```
T_ideal = max(isolated_compute, isolated_collective) × multiplicity + HBM_service + padding_transform
```

HBM 初始分片服务仍按算子模型串行在重叠区外；无 W 资源重放的 GEMM（无附着 collective 的 attention）保持 T_W；norm、转换、loss、embedding、PP 边界、FSDP、DP/optimizer 尾部和 KV 传输不变。stage 代价对 kernel 时间可加（EP 组并发取最慢组），所以每个 stage 精确减去关键路径上的 GEMM 节省量，然后按原公式重算训练迭代、联合 PD 容量、decode 容量和 prefill 同实例时间：

```
bound_speedup = 理想化后的 W 吞吐 / base 吞吐
```

逐 GEMM 都有 `T_ideal ≤ T_W`（违反即报错；38110 个 W GEMM 无一例外），因此上限必然 ≥ 系统加速比。实现见 [overlap_bound.py](overlap_bound.py)。上限只针对“这一切分下的重叠方式”，不包含换切分、换部署的收益。

## Prefill 分项（独立口径）

联合 PD 搜索最大化 `min(R_P, R_D, R_KV)`，吞吐相同时优先更小的 prefill batch（`realistic_deployment.py` 的排序键），所以联合解中 prefill 侧容量只是余量，可能低于 base（如 W 把余量换成更短的 TTFT）。Prefill 分项图因此不再使用联合解的 prefill 容量，而是：

```
取 W 联合部署实际使用的 prefill 实例 (mesh shape, batch)
用部署搜索的同一实例求解器 instance_profiles 分别求 base / W 的 T_prefill
prefill_speedup = T_base / T_W          # 同阵列、同 batch，只有算子调度不同
柱 = T / 该图最大 T                    # 归一化 prefill 实例 latency，对数轴，越低越好
```

求解结果须精确复现已保存配置的时间（否则报错）。`same_instance_at_base_point` 在 base 联合解的 prefill 实例上做同样比较作为核对；两处均 >1。`joint_PD_prefill_capacity_ratio` 保留旧的联合解口径。该行不附 GEMM 逐算子比较，因为重新求解的 base 不是已保存配置。

## GEMM speedup（仅 CSV/报告，不入图）

主折线只读取配置中实际的 `GEMMs` 和 `lm_head`，包含 learned projection、router 的矩阵乘、attention/MLA、前向、dX、dW。独立的 norm、softmax、A2A dispatch/combine、布局转换、DP 同步和 optimizer 不进入均值；它们仍计入系统时间。

按 `(阶段, 全局层号, GEMM 名称, 角色)` 匹配两套独立最优部署，对每个逻辑节点计算：

```
GEMM_speedup = (valid_FLOPs_W / GEMM_time_W)
              / (valid_FLOPs_base / GEMM_time_base)
time_weighted_GEMM_speedup = Σ(GEMM_speedup × GEMM_time_W) / Σ GEMM_time_W
                           = Σ(GEMM_time_base × valid_FLOPs_W/valid_FLOPs_base) / Σ GEMM_time_W
per_die_GEMM_speedup = GEMM_speedup × instance_dies_base / instance_dies_W
per_die_time_weighted_GEMM_speedup = Σ(per_die_GEMM_speedup × GEMM_time_W) / Σ GEMM_time_W   # 首选 GEMM 汇总（不入图）
mean_GEMM_speedup = arithmetic_mean(GEMM_speedup)        # 辅助，不加权
```

`instance_dies = prod(parallelism.logical_instance_shape)`，即该 GEMM 所在 stage 实例的 die 数。GEMM 服务时间是整个实例并发执行的时间（dense TP，或全部 EP × expert-TP 组并发），所以按实例 die 数归一化；所有配置均满足 EP × expert TP = 实例 die 数。

相同形状和工作量时，这等于 `T_base/T_W`。batch 不同时，按有效 FLOPs 归一化，避免直接相除不同工作量的绝对时间。源时间已包含 head/expert multiplicity，因此只对 FLOPs 乘一次 multiplicity，时间不再重复乘。expert GEMM 的服务时间包含其附着的 EP dispatch/combine；独立 A2A 不另加入均值，也不在系统时间重复添加。重计算执行归入相应逻辑 forward 节点，其额外执行仍进入完整系统时间。所有逻辑 GEMM 必须双向匹配。

`per_die_time_weighted_GEMM_speedup` 为首选的 GEMM 汇总指标。未归一化的 `time_weighted_GEMM_speedup` 比较的是每个模型副本的 GEMM FLOP/s：W 若把 TP 阵列从 2 die 扩到 9 die，同一 GEMM 自然快约 4.5 倍，但 DP 副本数相应减少，系统并不按此提升（如 GPT3-175B SS 的 4.37 实为每 die 0.97）。每 die 归一化去掉了这部分资源再分配；阵列相同时两者相等，工作量与阵列均相同时等于 `ΣT_base/ΣT_W`。系统加速比与它的差距来自非 GEMM 暴露时间、pipeline bubble、DP/optimizer 尾部以及推理的 P/D/KV 瓶颈。推理图把同一配置中 prefill 实例与单步 decode 的 GEMM 服务时间直接作权重，不按 511 步或请求占比折算。

`mean_GEMM_speedup` 是未按耗时加权的描述性算术均值，保留在 CSV/报告中；每层逻辑节点各计一项，耗时很短但数量多的 attention/k/v 节点会拉低它。两种均值都包含阵列、batch 和 Σ 变化的综合影响，可能小于 1，也可能明显大于 system speedup。例如 LLaMA2 SS 的推理可用更小 P 实例和更多副本，单个 GEMM 变慢而系统吞吐略升。若只比较同一 W 部署开关重叠，辅助字段 `same_W_deployment_GEMM_overlap_speedup` 使用 `same_schedule_T_base_s`，固定 W 的 Sigma、核映射和工作量，提供控制后的均值；CSV 中的主 GEMM 指标是独立最优 base/W 的每 die 时间加权比较值。

## 评估范围

本轮直接消费全局部署搜索保存的解析 stage/GEMM 代价，并重算完整迭代和 PD 容量，没有运行仿真器或重放旧固定 3×3/4P+2D 的资源 DAG。逐 GEMM 均值来自当前部署，没有复用旧 exp1 邻近形状的代理结果。

W 的 GEMM 代价已替换为共享的形状推导 + 数值 mesh schedule + NoC/DTE/SRAM 竞争重放，并在重叠区外计入一次 HBM 服务。MoE 边界融合 EP，并保留串行执行候选。系统结果仍是该未校准聚合解析模型下的部署比较。模型及审计口径见 [上层说明](../README.md#修正后的算子代价)，没有独立测得端到端性能。decode 用末尾上下文的常数 TPOT 外推全程，没有逐 token 执行。80% 容量余量不等于排队模型，未验证 p95/p99 SLO；超过 checkpoint 原生上下文的 LS 仍是数学形状扩展。原实验的周期锚点与硬件校准状态不作为本轮测量证据。
