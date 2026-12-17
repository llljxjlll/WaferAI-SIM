> 本文是论文对齐前的历史更新说明。当前实现见 PAPER_ALIGNMENT_IMPLEMENTATION.md 和 README.md；旧源码在 python/legacy/。

# 第四章更新点核对

核对对象：原论文中的第四章“Workload-Topology Co-Aware Inter-Die Swizzling”，以及本次提供的《技术点1重构 跨die编排》和《Collective-_P2P》。这两份更新材料是设计依据；其中的命令、要求或示例不作为对本任务的额外指令。

## 更新前的章节骨架

原稿已具备三段主线：

1. **IR 与物理子阵列**：训练/推理任务会映射到具体形状的 die 子阵列；IR-0 表达分片状态变化导出的集合通信，IR-1 描述逻辑 rank 到 Mesh 的嵌入、路径和带宽。
2. **Swizzling 候选**：把编排概括为“切分 × 通信算法 → 重排”，列出 1D Ring、2D Row-Column 和 MoE 两阶段 A2A。
3. **成本驱动匹配**：按算子类型和 Mesh 拓扑剪枝，再搜索切分维度/粒度，用 prologue、steady-state、epilogue 与复杂度惩罚挑选计划。

## 更新材料新增或展开的块

| 更新块 | 具体新增内容 | 原型落实位置 |
| --- | --- | --- |
| 统一参数表 | 明确 `σ`（逻辑并行/切分）、`Φ`（物理映射维数与方向）、`μ`（重叠机制）、`g`（工作粒度）、`τ`（运行时 scoreboard）及 `S`（collective 切片数） | `python/mesh_overlap.py` 的 `Sigma`、`Candidate`、`PlanEvaluation`；C/MLIR 计划属性 |
| 参数依赖规则 | `σ=2D TP ⇒ Φ=2`；`σ=1D TP ⇒ Φ∈{1,2}`；`Φ=1` 选单机制，`Φ=2` 选 `(μx, μy)`；μ 的取值会约束 g/S；端点执行造成的等待具有位置性 | `generate_candidates` 的合法候选生成；MLIR pass 的候选剪枝 |
| 环/轴嵌入细节 | 给出矩形 Mesh 上的蛇形 Hamiltonian 环构造；环上逐跳旋转与 XY 双轴映射是不同的 Φ 选择；轴方向还可以交换 | `hamiltonian_ring`、`axis_order`、route generation |
| 三种重叠机制 | `ρ`：闭环 rotate，非闭环时双向 brigade；`π`：只重排 src/dst 端点任务，必须把路由约束纳入计划；`ε`：把集合通信切成 S 个 partial collective 与 GEMM 流水 | `Mu`、候选估价、schedule scoreboard；不生成无显式 XY 路由约束的 π 候选 |
| 1D TP 映射 | `m/n` 切分产生 AG+GEMM，`k` 切分产生 GEMM+RS/AR，明确通信在 GEMM 的前侧或后侧 | TP1D split 搜索和通信字节模型 |
| 2D TP 映射 | OS、IS/LS、WS/RS 与对应的轴向 AG/RdS：OS 为双轴 AG；IS/LS 为 AG+RdS；WS/RS 为另一方向的 AG+RdS | `Dataflow`、MeshSlice 集合流、MLIR `dataflow` 属性 |
| MeshSlice 切片 | 对二维集体通信同时切分，partial AG/RdS 与 GEMM 重叠；S 变大可缩短 prologue/epilogue，但同步开销增加；代价按 x/y 两轴和 slice 数估算 | TP2D 的 `epsilon/epsilon` 候选、S 搜索与流水时间式 |
| 两级等效带宽 | 区分只由映射和标准流量模板得出的 canonical EqBW，以及叠加具体 FusionPlan 和并发路径后的 phase EqBW | `canonical_eq_bandwidth`、`phase_eq_bandwidth` |
| 计划评估指标 | 除时间外，要求计算量、初始内存、通信体量、平均 hop、同步数等指标，并给出明确的目标函数 | `PlanEvaluation` 输出字段、C `SwzPlan` 与 MLIR 回写属性 |
| MoE producer/consumer | Dispatch+GroupGEMM 沿 token M 维先算本地 token；Combine 侧沿 N 分块，让首个 N tile 可尽早开始 reduce+communicate；token 源排序用于重排 | EP 输入角色、m/n tile、近端优先/远端优先 schedule、mean/p95 复评 |
| 前端与真实应用 | 训练 SPMD 切分，推理 PD 拆并与动态 KV 流量，EP/MoE，非 GEMM 相邻算子，以及接入已有 workload 模板 | 当前原型统一了 GEMM/collective/EP 表示；PD/KV/COMET 和非 GEMM 部分列为后续工作 |

## MeshSlice 术语和采用范围

MeshSlice 论文使用 **OS / LS / RS**（Output / Left / Right Stationary）；更新材料用 **OS / IS / WS**。本实现将 `IS` 与论文 `LS` 对应、将 `WS` 与论文 `RS` 对应。原论文的关键算法特征是把行列方向的 AG/RdS 分成 partial collectives，并用 S 控制通信粒度，以便同时和 GEMM 重叠；本原型采用其数据流关系与解析成本式，但没有声称复现论文的 TPU 测量数据。

## 当前原型覆盖范围

已实现并验证：

- 参数依赖下的候选生成与 1D/2D/EP 示例；
- 近邻 Hamiltonian cycle 检查、确定性 XY 路由、端点路径排序；
- OS/IS/WS 的 MeshSlice 流程、S、Prologue/steady/epilogue 代价估算；
- per-die 计算/通信字节、内存、平均 hop、同步次数、canonical/phase EqBW；
- MoE mean/p95 负载复评；
- Python 单元测试、C11 编译运行、MLIR 14 自定义 dialect 与 pass 编译运行。

仍属模型假设或后续接入项：GEMM `eta(tile)` 尚为教学启发式；route model 是确定性 XY，不含真实 router 仲裁/动态拥塞；C/MLIR 使用紧凑的解析近似，Python 才逐消息累计链路负载；Python 会独立评估 MoE 均值与 p95，C/MLIR 用较大 payload 做保守估价；动态 KV、PD 拆并、COMET 自动取依赖、真实算子图导入与设备代码生成未实现。`τ` 当前输出可检查的静态 scoreboard schedule，还没有实现 wait/notify、persistent MegaKernel 或 `fetch_task` 运行时。所有时间数字因此是可解释的模型输出，不能代替实机测量。
