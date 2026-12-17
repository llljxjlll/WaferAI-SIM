> 2026-11-12 更新：当前 `new_exp2` 主结果已改为 H1024 资源重放模型，输出 `exps/new_exp2/res_resource_h1024/`。以下旧的 `T_W=max(service, comm_lower)` 和暴露 EP A2A 公式仅描述历史实现；当前实现、运行命令和最优性边界以 [new_exp2 README](../exps/new_exp2/README.md) 为准。

# 负载级全局 Σ 部署搜索

本模块实现 `exps/new_exp2/plan/find_opt_sigma.md` 的解析部署实验，支持六模型和自定义 `Model`、训练/prefill/decode、外部硬件 JSON。它不启动仿真器。代码包括 `deployment_space.py`（输入与物理拓扑）、`deployment_dp.py`（GEMM/布局代价与层内 DP）、`deployment_search.py`（容量、PP 与外层搜索）。


## 当前主实验：资源预算与联合 PD 目标

当前主实验改用 `realistic_deployment.py` 和 `run_realistic_deployment.py`，配置在 `exps/new_exp2/configs/experiment_realistic.json`。完整参数、运行命令和结果索引见 [实验说明](../exps/new_exp2/README.md)。下文的固定 batch、无预算最短延迟搜索继续保留为底层 API 和旧实验入口；它不是当前主实验的外层目标。

训练在固定 global batch=1024 和 wafer 预算内枚举 micro-batch，最大化 tokens/s。PD 在共享预算内联合枚举 P/D 物理矩形、batch、独立副本数与一刀分区摆放，最大化服务时间约束下的稳态容量代理。网络和本地带宽划分为 KV 的 25% 与算子的 75%，KV 路由负载参与联合选择。prefill 的完整 KV 在 handoff 前驻留，decode 按生成末尾上下文核算容量。无排队/尾延迟验证，不能称为已测线上 goodput。

导出为 base/W 各自保存实际执行的 Scenario，允许两者选择不同 batch/micro-batch。推理 config 的算子轨迹是一份实际位置的代表实例，fleet 中保存全部副本坐标和共同策略。原延迟目标结果在 `exps/new_exp2/res_latency_only/`，新结果在 `res/`。不同 batch 的阶段时间比不是公平的重叠加速比，应比较同一预算/请求长度/SLO 下的容量。

## 输入

硬件为同构矩形 wafer：die/core 网格可任意改变，算力由 PE 数、时钟和每周期 FLOPs 推导；HBM/SRAM 容量、带宽、D2D X/Y 带宽、启动/跳延迟、跨 wafer 链路均为显式参数。支持停用 die、定向链路带宽覆盖，以及稀疏/跨 hop 的逻辑组。合法性限制见 `Hardware`，不把 6×6 写死在搜索器中。

图示硬件配置在 `exps/new_exp2/configs/hardware_baseline.json`。图外参数明确列为假设：1 GHz、2 FLOP/PE/cycle；HBM3 每栈 16 GB、819.2 GB/s 来自论文 Table 5 后的说明；90% HBM 可用来自 workload.md；跨 wafer 100 GB/s、1 μs 是可修改的解析参数。3 MB SRAM 按项目既有配置解释为 3 MiB/core，16 core/die 共 48 MiB。HBM 是十进制 GB。

控制器数、DTE 通道数、router primitive 等图示字段被完整保存。负载级模型不做这些微结构的逐周期仿真，其影响需要通过带宽、启动延迟和效率参数表达；不会给未知微结构虚构额外收益。模型中 PE、HBM/SRAM/NoC 总带宽和 SRAM tile 可行性实际进入时间/容量计算。

模型参数复用 `exps/exp2/exp2_1/manifests/models/` 的本地冻结清单，并记录 digest。MHA/GQA 包含 Q/K/V/O 和 MLP；GPT3 用 fused QKV；SwiGLU 的 gate/up 合成同一个 GEMM；DeepSeek 保留前三个 dense 层、58 个 MoE 层和 shared expert。MLA decode 使用 latent KV / absorbed attention 路径，不把 KV cache 错算成 128-head 的完整 K/V。

负载设置保存于 `experiment_paper.json`：

- 训练/prefill S=2048、32768；decode context=2048、32768，global batch=64、512，对应论文 §7.3。
- 论文没有明确训练 global batch/micro-batch 和 prefill batch。训练 micro-batch=1 采用 workload.md；global batch=4 是依据论文四个 DP 组作的显式假设；prefill batch=1。未虚构 TPOT SLO。
- 六模型 × 八个场景，共 48 个。超过模型原生上下文的 LS 是论文形状扩展，配置标出 `native_context_exceeded`，不宣称原始 checkpoint 原生支持。

## 搜索域和目标

实例只枚举可嵌入硬件的物理矩形 r×c：1≤r≤die_rows、1≤c≤die_cols，TP=r*c。DP 副本按行优先放置在互不重叠的矩形中，放不下就拒绝，不再退回 flat/folded rank 映射。因此 6×6 wafer 不存在 1×32、4×8 或 3×12 的实例阵列。EP–TP 子组在父矩形内做因子分解，可有跨 hop 间隔，但每个方向仍受父阵列限制。转发可使用未参与计算的 die，所有真实路径都计费。

DP 遍历固定 global batch 的因数，并受每张 wafer 能容纳的完整实例数限制。训练同时枚举 ZeRO 0/1/2/3 和 selective/full recompute。ZeRO-3 代表在 DP 组内 FSDP。PP 通过 DP 遍历 1..模型层数及全部连续层切分。

遵照 workload.md 的资源组织，本实验只有 PP 跨 wafer；一个 stage 使用一张 wafer，DP 副本在该 wafer 内，因此 wafer 数=PP 度。这是保存下来的部署策略，不代表所有可能集群拓扑的无条件最优。默认不设固定 wafer、PP、DP 度；可以通过 `Domain` 收窄域。Dense GEMM 的权重全 TP 分片，expert GEMM 的权重按 EP×TP 分片。DP 副本使用相同 SPMD 策略，expert TP 组使用相同 SPMD kernel 模式。

目标是固定 global batch 下最短 iteration latency / prefill TTFT / decode TPOT，与最大 batch 吞吐等价；不按重叠收益挑选负载。无 wafer 上限时，最快配置可能超过容量最低 wafer 数。`resource_pareto_*` 额外保留每个 wafer 数下的最短时间，不把更多资源的结果说成同资源比较。

## 代价和布局

普通 learned GEMM 的候选包括 1D N、1D K 以及 2D K×N，符合外层权重全分片条件；单个 die、边界约束和整除会进一步缩小候选。dW 可使用完整论文 Σ 空间，但它的输出拥有者必须与前向存储权重完全相同。

每个 learned linear 把前向、dX、dW 作为绑定决策：dX 的参数布局必须是 W 的转置；dW 结果布局必须等于 W 的存储布局。后向激活转换和前向链镜像的额外代价均计入。full recompute 添加一次前向。词表允许显式尾部 padding，额外 logits 被 mask，额外权重计入 HBM，原始和 padded GEMM 形状都导出。`Domain.weight_padding=False` 保留精确权重维；`True` 在原候选之外增加统一权重存储 padding 策略。token 维 padding 单独记录。

同一计算/存储布局下：

```
T_service = max(FLOPs/(u*F), local_bytes/local_bandwidth)
T_base = T_service + T_comm_base
T_W = max(T_service, T_comm_lower)
```

这是部署方案中的相加/理想重叠模型，不是细粒度 overlap execution 的测量值。通信下界与物理路径的链路负载相交，长 hop 或共享链路不能继承 dilation-one 的等效带宽。分区切分和通信张量推导复用当前 `paper_scheduler.py` 的类型/规则。

层内图由以下结构组成：norm → Q/K/V 分支 → attention → O → residual；norm → FFN → residual。Q/K/V 共享输入，没有错误串成 Q→K→V。MLA low-rank 的 q_a→q_b、kv_a→kv_b 在分支内联合做 DP，枚举中间布局而非提前转到 attention 布局；attention 的 head/sequence 布局约束和 KV ownership 被保留。norm 隐藏维分片时支付额外 scalar reduction。两条 residual 环分别闭合。

相邻布局相同时转换为零；从复制到分片可以本地切片；其它 AG/A2A 转换按实际路线计费。MoE 是 router → A2A dispatch → expert FFN → A2A combine，A2A 按方案作为 τ 显式暴露在两套模型中。本次全局部署实验不把跨算子 EP A2A 重叠收益提前加入 W；后续 fused 单算子实验可单独研究。所有同时执行的 expert TP 组的流量被共同累计到物理链路。

MoE 路由采用均衡 round-robin / ceil 行数的解析假设，驻留权重包含全部 experts，活跃 experts 单列。未输入真实 token 路由 trace；模型采用最忙 EP 组的 padded SPMD 工作量。这一假设会影响实际部署排序，结果文件不会标成仿真确认的最优。

Attention 的前后向矩阵乘和 MLA absorbed GEMM 都导出，保留 per-head GEMM 形状和 batch/head multiplicity。attention 不获得额外 collective overlap credit。汇总配对中的 `execution_kind=distributed_batched_attention` 表示 head/query 分配的批量问题：M/N/K 是每 head 全局矩阵形状，multiplicity 是矩阵数；必须结合 input_layout 还原 query/head 分配，不能把它当作一个在所有 die 上协作的 learned GEMM。softmax、norm、activation、embedding、loss、AdamW 使用显式带宽/vector 解析时间；未输入 replay trace，故不是伪造的 trace 重放数据。

## 全局 DP 与容量

层内 Viterbi 以激活布局为状态，用布局转换 τ 衔接候选，并闭合 residual。不会把每个 GEMM 的局部最快 Σ 贪心拼起来。

模型层之间保留 `(time, saved/KV memory, transient peak)` 的精确 Pareto frontier；容量检查使用每个 rank 的最大占用，不只检查 wafer 总量。前沿用 Fenwick prefix-min 索引验证支配，不截断到 beam/top-k。训练状态按 ZeRO 公式计费，1F1B activation in-flight 取 `min(micro_batches, distance_from_last_stage+1)`。保存激活遵循方案中的 34*s*h / 2*s*h 模型，MoE 系数取 1.5。Decode 按实际缓存布局的最大 rank 计算 KV，MLA latent cache 不按 head 数错误地缩小。

PP 用反向连续分段 DP，一次求出各个 PP 度：训练目标为 `(micro_batches+PP-1)*max(T_stage)+max(exposed DP sync + optimizer)`；推理为各 stage 时间与 PP 传输之和。每个 PP 度都保存最优，因而可形成资源 Pareto。

容量求解还先检查权重 + 各层最小保存/KV + 必需 transient 的必要条件；不可能装下的 stage 直接拒绝。相同 transient 的二维时间/内存前沿使用排序前缀最小值，与完整三维支配测试等价。

此外，每个 PP 度使用最短 layer 代价与 PP 传输构造外层时间 LB。只有该 LB 差于相同 PP 度的已知可行配置时才删除整个候选族，保留全局最优和每个资源点的最优。`prune_outer=False` 可关闭它做小规模对照。

保证是上述明确搜索域和解析时间/内存模型内的最优，不包含任意异构分区、跨 wafer TP/DP、任意无规则空间 packing 或真实流控的最优性声明。

## 运行与输出

从仓库根目录：

```bash
python3 Mesh-Overlap-Scheduler/python/build_deployment_frontier.py
python3 Mesh-Overlap-Scheduler/python/run_global_sigma.py \
  --hardware exps/new_exp2/configs/hardware_baseline.json \
  --experiment exps/new_exp2/configs/experiment_paper.json \
  --output exps/new_exp2/res --workers 4
```

`--models llama2_7b`、`--phases training` 可筛选；`--resume` 续跑相同代码/输入的已完成场景。改变硬件或实验参数时使用新的输出目录，避免混合。worker 按模型×场景分配到进程并行，所有部署仍是解析计算。

每场景目录有 `config_base_star.json`、`config_W_star.json`、`gemm_submesh_pairs.json/csv`、`topologies.json`、`summary.json`。两个最优配置分别独立搜索，`deployment_gemm_submesh_pairs.json/csv` 保留两者的完整配对并集，包括前向、dX、dW、recompute、attention 和 LM head。单算子主表 `gemm_submesh_pairs.json/csv` 则在该完整场景内，按有效 M/N/K 各取一个实际 W 代表配对。每条配对记录出现次数、部署位置、实际/填充形状、Σ、输入/权重/输出布局、EP 嵌套上下文和拓扑 ID。同样 TP shape 但不同 EP 上下文不会错误合并。

`topologies.json` 包含每两个 die 的 hop 矩阵和完整路径、逻辑边的真实 hop、路径瓶颈带宽、transit die 与 dilation。逻辑 submesh shape 不是物理 hop 的替代品。

汇总后有 `all_gemm_submesh_pairs.csv/jsonl`、`optimal_configs.csv`、`index.csv/json`、`model_catalog.json`、`validation.json`。配对的 `normalized_gemm_work_share` 是全部 GEMM 工作时间的归一化权重，不是把并发工作之和冒充端到端墙钟占比。

PD 主实验采用分离部署。由于没有给定请求输入/输出长度分布，本次分别优化 P/D 两阶段，没有声称求出了 P:D goodput 最优比例。`pd_deployments.json` 给出独立资源池和每请求 KV handoff 字节/时间，未给这部分记 GEMM overlap 收益。

验证包括层内 DP 与暴力组合、PP DP 与全部 cut、外层剪枝开关、内存 Pareto 索引与朴素支配、任意网格、前后向绑定、容量失败和 MoE 路径导出。全结果审计重新检查容量、梯度存储、所有物理路径和配对次数。

## 精确搜索的运行优化与几何解释

对内存不紧张的 stage，先求忽略容量的最短布局路径。如果它的最大 rank 权重/保存激活/KV/transient 之和满足 HBM，这条路径就是容量约束问题的最优解，直接作为证书返回；不满足时仍运行完整 Pareto DP。这是精确可行性证书，不是 beam 截断。首尾 embedding/LM head 的参数驻留只收紧容量，不改变内部层的时间/内存标签，因此共享一个内部层前沿，再按边界参数字节过滤。测试同时关闭证书、容量必要条件和边界共享，对照原始完整内存前沿。

阵列 shape 和物理范围都必须在硬件内。实例 `logical_grid_shape` 等于实际矩形，EP–TP 子组的逻辑 r×c 可以带物理 stride，其 bounding box 也不能超过硬件。`array_rows/array_cols` 是硬件阵列维度；`input_layout.rows/cols` 等字段是张量切分份数，允许 36 份，它们不代表 1×36 的硬件阵列。嵌套顺序名称不保证物理紧凑性，最终以 hop/dilation 数据为准。

本轮加入严格物理矩形约束后，48 个场景全部重跑，没有复用旧配置。上一轮含折叠阵列的 padding 结果归档在 `exps/new_exp2/res_padding_folded`，更早的无普通权重 padding 结果在 `res_no_weight_padding`。当前几何搜索域变小，旧的非法阵列最优时间不再是当前问题的可行上界；`compare_deployment_geometry.py` 描述阵列和时间变化，不声称单调加速。

## 精确前沿加速

`build_deployment_frontier.py` 用 C++17 编译一个可选的支配索引。它只将数值标签的排序/Fenwick 支配测试放到原生代码，候选、双精度比较和稳定平局顺序与 Python 完全一致；回归测试逐对象核对保留序列。共享库和 C++ 源码均核对 SHA-256。未构建、二进制不匹配或无法加载时自动回到原有 Python 精确实现，不影响最优性，也不启动仿真器。

无资源上限时，MoE 的时间/容量前沿可达到十万级标签，边界场景会耗时数分钟至数十分钟；不能把方案中“小外层域、忽略内存前沿”的几秒估算当成当前全搜索域耗时。每个实际场景耗时写入 `index.csv` 的 `search_s`，运行历史保存等价优化前的源码快照。

## 可选权重 padding 存储策略

正式配置 `experiment_paper.json` 设置 `domain.weight_padding=true`。外层对每个实例 TP 大小 P 同时枚举：

1. 原来的精确权重存储，不改普通 K/N，词表保留原有处理；
2. 实例统一对齐存储：`Kp=ceil(K/P)*P`，`Np=B*ceil((N/B)/P)*P`，其中 B=2 表示 fused gate/up，B=3 表示 GPT3 fused Q/K/V，其余为 1。

expert TP 子组沿用父实例的 P 对齐契约，再在自己的 TP 数上分片。由于 expert TP 整除 P，该格式支持其全部合法 Σ；不同 EP 方案的全部驻留参数量保持一致。这样权重/优化器状态字节数不随层内 Σ 或 EP 的局部选择漂移，原有链式 DP 和 stage 支配条件仍成立。MLA decode 的 absorbed per-head kv_b 权重保留原批量格式，不虚构一个未执行的 TP kv_b GEMM。

这是一项明确的统一存储策略，不是逐 Σ 枚举任意最小 padding；最优性限于精确存储与这一统一存储策略的并集。已精确对齐、padding 不可能改善时间或容量的重复策略直接删除。

每个 linear 的前向、dX、dW 共用 `parameter_padded_shape_KN`。fused 输出块分别补齐、按 rank 打包，避免 gate/up 或 Q/K/V 发生错位。补齐区为零，算子边界使用有效视图；attention head 数、norm 统计维、残差宽度、router 专家数和 loss 词表均保持有效尺寸，额外 router/logit 项在选择或 softmax 前被排除。训练梯度同样保留零 padding。

时间模型按实际 padded M/N/K 计 FLOPs、局部字节和路由流量，并在 base/W 中显式暴露 padding 写入/屏蔽的带宽时间。容量按 padded 参数计算所有专家的权重、梯度和优化器状态；额外 activation scratch 使用覆盖所有 Σ 的上界，单列 `padding_scratch_upper_bytes_per_die`。有效激活保存与 KV 维度不因临时 padding 改变。DP/FSDP/Adam 流量也使用实际驻留参数量。

配对导出保留原始与 padded M/N/K，以及 `parameter_valid_shape_KN`、`parameter_padded_shape_KN`、`parameter_alignment`、`parameter_output_blocks`、`padding_transform_s`。后续单算子实验需读取这些物理尺寸和 fused packing 约定，不能只运行原始维度。

历史 padding 开关对照（两轮都采用旧几何规则）：

```bash
python3 Mesh-Overlap-Scheduler/python/compare_deployment_padding.py \
  --previous exps/new_exp2/res_no_weight_padding \
  --current exps/new_exp2/res_padding_folded
```

生成 `padding_comparison.csv/json`、`padding_submesh_distribution.csv`、`gemm_counts.csv`。对照保持硬件、模型、场景及其它搜索域相同，并逐配置验证原最优时间上界没有丢失。

## 每个完整场景的单一阵列

场景键是模型、training/prefill/decode、序列/上下文长度和 global batch。不跨场景合并。`case_mesh_configs.csv` 每个场景恰好一行，主阵列取自 `config_W_star.json`，base/W 的端到端部署仍各自独立。MoE expert 算子使用该主阵列中的 EP–TP 子组。

在每个场景内，以有效 `(M,N,K)` 为键，只选一个实际 W 配对。先选 W 中执行次数最多的拓扑/EP 上下文，平局按坐标和稳定 ID；在其中再选出现次数最多的实际 Sigma。它是后续单算子实验的代表，不会替换端到端的其它实际执行。所覆盖的算子名称、角色、原始配对 ID 和次数全部保留。

`submesh_options_per_gemm.csv` 每行的 `submesh_variants` 恒为 1，且 `(model,scenario,M,N,K)` 不重复。`benchmark_work_share_W` 汇总该形状所有实际 W 执行的工作权重，每场景之和为 1。原 `normalized_gemm_work_share` 仍是被选记录自身在完整轨迹中的份额，不应用作代表样本的覆盖权重。

完整的 base/W 配对及位置、Sigma、EP 路径在 `all_deployment_gemm_submesh_pairs.csv/jsonl` 和各场景 `deployment_gemm_submesh_pairs.json/csv` 中，审计使用完整轨迹核对容量、前后向绑定和次数。主表 `all_gemm_submesh_pairs.csv/jsonl` 只包含单一代表。

```bash
python3 Mesh-Overlap-Scheduler/python/compare_deployment_geometry.py \
  --previous exps/new_exp2/res_padding_folded \
  --current exps/new_exp2/res
```
