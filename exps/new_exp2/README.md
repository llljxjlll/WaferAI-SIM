> 当前主实验：dense TP 与所有 MoE expert TP 均要求 **≥2**，覆盖训练、prefill、decode。硬件沿用 H1024，结果目录为 [res_resource_h1024_tp2](res_resource_h1024_tp2/)。上一轮允许 TP=1 的结果保留在 `res_resource_h1024/`，对应端到端产物归档到 `exp2/*_tp1_allowed/`。
>
> 重做全部实验：`python3 exps/new_exp2/run_tp2_rebuild.py`。该入口并行执行 PD 与训练候选，全部结束后统一审计并生成端到端指标、四张图、报告和测试日志。约束配置见 [experiment_tp2.json](configs/experiment_tp2.json)。本轮所有配置重新搜索，不复用上一轮的最优部署或 micro 缓存。

# 有资源预算的负载部署实验

本轮按修正后的 `new_exp1/operator_overlap` 算子逻辑重做，使用 [H1024 配置](configs/hardware_h1024.json)：每 die 1024 TFLOP/s，4×4 core，NoC/DTE 256 GB/s、每 core SRAM 1 TB/s。HBM 四个 16 GiB stack、每 stack 256 GB/s，与 exp1 的审计参数一致；端到端计入其服务时间。原 131.072 TFLOP/s 的理想重叠结果保留在 `res/`，不能把新旧吞吐差都解释为算法收益。

本轮目标是为训练、PD 分离推理的 prefill/decode 选择实际可部署的 TP/EP 阵列及全局 Σ。负载建议见 [plan/workload.md](plan/workload.md)，确认的实验设置在 [configs/experiment_tp2.json](configs/experiment_tp2.json)。硬件采用 [6×6 die、每 die 4×4 core 的 H1024 配置](configs/hardware_h1024.json)。所有结果均为解析搜索，不调用仿真器。

训练固定 global batch=1024，在 micro-batch=1/2/4/8/16/32、DP、PP、ZeRO、recompute、物理矩形和 Σ 上搜索。六模型的 wafer 预算依次为 1/1/2/4/1/6，目标是在预算内最大化有效 tokens/s；只有 PP 跨 wafer，每 stage 占一张 wafer。预算是上限，未使用资源仍记入预留预算，不能将不同模型的原始吞吐直接比较为效率。

推理 SS/LS 输入为 2048/32768，输出 512 token，prefill 产生首 token，decode 执行 511 步；decode 按最长上下文 `prompt+511` 估计全程容量与最慢服务时间。prefill batch=1/2/4/8，decode batch=1 到 1024 的二次幂，实例 batch 与副本数分开搜索。两个阶段共同使用 1 张 wafer，405B/DeepSeek 共同使用 2 张。TTFT 服务时间上限为 SS 2s、LS 20s，TPOT 服务时间上限为 50ms。

推理联合选择 P/D 阵列、batch、副本数和实际位置，最大化 `0.8 × min(P 请求容量, D 完整请求容量, KV 传输容量)`。每个 wafer 枚举一刀横/纵切分的 P/D 区域，或整张用于 P/D；区域内按行优先摆放同形矩形。这是明确受限的实际摆放域，不是任意矩形混排的无条件全局最优。每阶段所有副本使用相同形状和全局 Σ。不能仅凭 die 数总和判断可放置，例如 3×3 与 4×6 不能同时放入一张 6×6 wafer。

为避免重复使用带宽，推理将 25% 网络与本地带宽静态预留给 KV，75% 给算子。KV 使用均匀分片的 P→D 分数流、XY/BFS 路由与固定跨 wafer 网关；链路负载和同步 prefill 批次 drain 时间参与外层比较，全部 prefill KV 在 handoff 前计入驻留。存在不同方向/覆盖链路时，算子代价使用最小带宽的保守均匀包络。该 KV 策略也是解析假设，未实现线上 KV 调度器或对实际缓存重分片的逐周期仿真。

这里的 0.8 是可修改的容量余量，不是排队模型。结果是满足**服务时间**约束的稳态容量代理；没有请求到达 trace，也没有验证 p95/p99 TTFT/TPOT 或线上 goodput。超出 checkpoint 原生上下文的 LS 仍只作数学形状实验。

```bash
python3 Mesh-Overlap-Scheduler/python/build_deployment_frontier.py
python3 Mesh-Overlap-Scheduler/python/build_resource_replay.py
python3 Mesh-Overlap-Scheduler/python/run_realistic_deployment.py \
  --hardware exps/new_exp2/configs/hardware_h1024.json \
  --experiment exps/new_exp2/configs/experiment_tp2.json \
  --output exps/new_exp2/res_resource_h1024_tp2 --workers 4
```

`--resume` 要求源码、硬件、负载、模型摘要全部一致；`--models`、`--tags SS LS`、`--kinds training pd` 支持子集运行。硬件及预算均可配置，不将 6×6 写死在算法中。外层布局/EP/Σ 和训练连续 PP 分段使用 DP/支配剪枝，最优性限定在离散 batch、物理摆放域及返回的算子候选内。核内模板按当前 local shape 的最小搬运量选取，重放使用聚合流体资源模型，不声称完整资源 DAG 的全局最优。允许精确权重与统一父 TP 对齐 padding 两种存储策略竞争。

主结果入口：

- [res_resource_h1024_tp2/optimal_submeshes.csv](res_resource_h1024_tp2/optimal_submeshes.csv)：每模型、SS/LS、训练/prefill/decode 的最优 W 父阵列、dense TP、EP/expert TP、batch、副本及预算。
- [res_resource_h1024_tp2/optimal_configs.csv](res_resource_h1024_tp2/optimal_configs.csv)：base/W 各自优化后的配置。推理两者可选不同 batch，因此不能把两者阶段时间之比当作重叠加速比；比较同预算的 PD requests/s。训练比较同 global batch 的 tokens/s。
- [res_resource_h1024_tp2/case_mesh_configs.csv](res_resource_h1024_tp2/case_mesh_configs.csv)：每个完整场景唯一的 W 主阵列，与已有作图工具兼容。
- [res_resource_h1024_tp2/pd_deployments.json](res_resource_h1024_tp2/pd_deployments.json)：base/W 的联合 PD 配置、全部副本实际位置、容量与服务时间。
- [res_resource_h1024_tp2/all_gemm_submesh_pairs.csv](res_resource_h1024_tp2/all_gemm_submesh_pairs.csv)：每场景每有效 M/N/K 的一个代表，含 TP/EP die 数、形状与 hop 摘要。
- [res_resource_h1024_tp2/all_deployment_gemm_submesh_pairs.jsonl](res_resource_h1024_tp2/all_deployment_gemm_submesh_pairs.jsonl)：base/W 全部算子配对；推理描述一个实际位置的代表实例，其余副本遵循相同策略，全部位置在 PD 配置中。
- 各场景 `config_base_star.json` / `config_W_star.json` 保存逐层 Σ，`topologies.json` 保存每对 die 的路径和 hop，含 EP–TP 嵌套中的非相邻 die。
- [res_resource_h1024_tp2/validation.json](res_resource_h1024_tp2/validation.json) 与 `resolved_inputs.json`：容量、物理摆放、SLO 服务时间、配对覆盖、源码和输入摘要。

原来无预算、固定 batch、只优化阶段延迟的 48 场景保存在 [res_latency_only](res_latency_only/)。本轮 batch 是决策变量，场景数为 6 模型 × 2 长度 × 3 阶段 = 36，旧的 decode batch=64/512 不再分别算作完整场景。更早的结果仍在 `res_padding_folded/`、`res_no_weight_padding/`。

采用最优 base/W 部署的端到端评估、GEMM-only 均值及训练/推理主图见 [exp2/README.md](exp2/README.md)。

## 修正后的算子代价

算子模型版本为 `resource_replay_h1024_v1`。`Mesh-Overlap-Scheduler/python/intra_die_model.py` 由 exp1/exp2 共用；exp1 的入口保留原默认值和 `--noc-gbps`。可选 C++ 加速器只求解相同的事件驱动 max-min 方程，源码/二进制摘要验证后启用；未编译时回退到 Python，`MESH_REPLAY_PYTHON=1` 可强制使用 Python。

每个合法 Sigma/orientation 保留原权重与边界布局契约，调用细粒度 mesh 搜索，再评价共享 16 核、静态分组和 phase-switch 映射。当前聚合重放中，同 Sigma/orientation 的 local shape 和资源字节量不随 Phi/机制/粒度变化，故保留其 mesh 最优即可最小化 `max(mesh, replay, route)`；没有跨不同边界状态使用全局 top8 截断。此结论限于该聚合模型，不能外推到逐切片资源 DAG。

`T_base` 是 HBM 初始分片读写 + 隔离计算/本地搬运 + 隔离 collective/端点服务；`T_W` 是同一 HBM 服务 + 联合资源时间 + padding 转换。HBM 明确在算子重叠区外暴露一次，不假定跨 GEMM 权重驻留缓存。W 同时保留串行执行作为合法选择，小 GEMM 不因启动或填排成本被强制减速。每条配置保存 base/W 各自映射及 W 映射下的串行对照。

MoE 的每个平衡 expert slot 将 dispatch/combine 附着到 expert fwd/dX/recompute 边界，dW 不额外附着 EP；总 A2A 字节量按 slot 分摊后乘回一次。TP 与 EP 的同时活跃流共同累计有向链路、注入/接收和 transit NoC。EP 使用显式均匀切片流水包络并检查 TP+EP buffering；每 slot 支付独立启动/route tail。融合后不再添加旧的外部 A2A 时间。均衡均匀分数流、聚合包络与转发不使用端点 SRAM/DTE，均为未校准的架构假设。

Attention/MLA 保留真实 per-head 形状、multiplicity 和 streaming HBM 流量，重算核内输入复用搬运；无附着 collective 的 attention 不获得通信重叠收益。布局转换使用路由链路和片内端点服务。DP、PP、norm、softmax、optimizer、KV 等仍按原端到端模型单独计费。

新增的逐 GEMM 审计包括 `communication_streams`、`HBM_service_s`、`same_schedule_T_base_s`、`resource_audit_per_matrix`（local shape、核映射、数值 schedule、隔离阶段、链路/端点/transit 字节和资源下界）。资源审计是一次矩阵调用的量，标量服务时间已含 multiplicity。fleet/DP 平移同时更新路由坐标。`W_lower_s` 只保留为旧工具兼容别名，当前含义与 `W_s` 相同，不再表示理想重叠下界。

新模型源码及硬件参与运行指纹；不同版本不能混合 resume。部署汇总会逐 GEMM 验证 HBM 单次计费、串行阶段相加、路由下界及固定阶段的重叠上限。该上限不约束独立 batch/阵列/副本部署的系统吞吐比。

上一轮执行时补齐了 Combine/梯度对 Dispatch 物理流的显式反向。历史 `res_resource_h1024/dense_ep_route_compatibility.json` 记录此次仅作用于非空 EP 流的精确补丁、原/新输入摘要、16 个零专家 dense 任务和 48 份未变配置的哈希。兼容复用先检查补丁只有两处 EP 调用变化、`Traffic().reversed()==Traffic()`、所有保留配置均无 EP，再重跑逐 GEMM 审计；原始 computed digest 保存在任务标记中。该兼容复用仅属于上一轮；本轮 TP≥2 的全部任务重新搜索。常规 `--resume` 仍要求摘要一致。

## 可选：并行训练候选

训练 micro-batch 候选相互独立。为了缩短重跑时间，可先用上面的入口加 `--kinds pd` 完成推理，再运行：

```bash
python3 Mesh-Overlap-Scheduler/python/run_parallel_training.py \
  --hardware exps/new_exp2/configs/hardware_h1024.json \
  --experiment exps/new_exp2/configs/experiment_tp2.json \
  --output exps/new_exp2/res_resource_h1024_tp2 --workers 10
```

此入口要求已有相同硬件/负载/模型/代价源码摘要。各进程仍调用原 `search_deployment`；所有 micro 结果齐全后，原 `search_training` 按原菜单顺序读取预计算结果，保持候选选择、平局规则、统计与导出。回归验证配置 ID 和目标时间逐项等于原串行流程。`training_micro_cache/` 保存本轮自产缓存与摘要；`parallel_training_execution.json` 保存执行入口源码摘要和缓存校验和。任务标记中的 `wall_time_s` 仅为合并/导出时间，完整求解计时见这些执行记录。普通完整入口仍可直接重现相同的科学结果。
