# paper/main.pdf 与 Mesh-Overlap-Scheduler 对照审阅

> 此文记录修正前状态。当前实现和验证结果见 [PAPER_ALIGNMENT_IMPLEMENTATION.md](PAPER_ALIGNMENT_IMPLEMENTATION.md)。旧代码已归档到 `python/legacy/`，下文旧代码行号只用于历史追溯。

审阅日期：2026-11-11。论文对象为 `paper/main.pdf`，标题为 *WiGHT: Hiding Communication in Distributed GEMM on Wafer-Scale Many-Core Chips*，共 18 页。下文页码采用 PDF 页序，与正文印刷页码一致。

**结论：设计方向部分匹配，但当前子项目不是新论文第 4 节的等价实现，现有输出也不能直接支撑论文的搜索效率或端到端性能结论。** 问题分为三类：通信与流水模型的正确性错误、候选空间与论文的语义差异、尚未实现的搜索和执行功能。

检查范围包括 Python V1/V2/V3、三个 V4 相关入口、C11、MLIR、测试和已有报告。以 V3 以及直接复用 V3 的 `v4.py` / `v4_tuned.py` 为主要分析对象。`generate_v4_v1.py` 有局部后处理修正，单独说明。本文没有把子项目未实现的能力直接推断为整个仓库未实现；外层 `llm/` 下另有编译器与仿真器代码，本次没有对其做完整审计。

## 对应关系

| 论文内容 | 项目现状 | 判断 |
| --- | --- | --- |
| §4.1：1D/2D 切分、物理映射、ρ/π/ε | 有相应枚举、候选生成和流量估算 | 框架匹配，具体语义有偏差 |
| §4.1：合法 Hamiltonian 环、轴向 Mesh、方向交换 | 有环构造、XY 路径与 `axis_order` | 基础能力匹配；V3 又把 Φ=1 的 ρ 改成开链 |
| §4.1：2D 每轴独立选择机制，共九种组合 | Python V3 枚举九种组合 | 组合数量匹配；C/MLIR 仅有 ε/ε 和 π/π |
| §4.1：Σ=(Σcomp,Σcomm)，g=(d,S,B)，每流缓冲数 b | `Sigma` 主要是 TP1D/TP2D/EP；单个 `split_dim/tile/slices`；无 b | 表达能力不足 |
| §4.2：计算与通信下界、1D ηmax=2、2D 轴负载平衡 | `v4.py` 有物理 Mesh 感知的 1D/2D 下界 | 部分匹配，仅类别级粗化版本 |
| §4.2：分区剪枝→机制区间剪枝→闭式参数细化 | V3 穷举；V4 主要只筛 1D/2D 类别 | 缺少后两阶段 |
| §4.2：latency / throughput / memory 与 Pareto 目标 | 多数路径使用耗时加复杂度惩罚；`v4.py` 按原始耗时排名 | 未实现论文多目标搜索 |
| §4.2：离线仿真校准、幸存候选精确仿真 | 默认参考为 V3 解析模型输出 | 不能代替论文的仿真证据 |
| §5–7：片内 CG 编排、硬件协同搜索、执行评估 | 不是此子项目的实现范围；MLIR 主要回写属性 | 不能由本子项目单独验证 |

## 1. 严重：ρ 流水时间可低于物理链路带宽下界

论文 §4.2，PDF 第 8 页，使用“瓶颈资源总忙时 + 流水首尾 + 顺序等待”的模型。计算与通信重叠不能减少链路必须传输的字节数。

`python/mesh_overlap_v3.py:2987` 先从通信单元时间减去 `input_hidden/output_hidden`，随后在 `:2995` 再把剩余通信时间与计算时间取最大值。这样把已经隐藏的通信又从瓶颈资源忙时中扣除了。

已运行的反例：

- Mesh=4×4，单向链路带宽=100 GB/s，M=N=K=2048，element_bytes=2。
- 候选为 TP1D、切 M、Φ=1、ρ、tile=128、S=1，其余使用 V3 默认参数。
- 按该候选自己生成的消息累计，每条有向链路中最大负载为 7,864,320 bytes。
- 仅该链路的带宽下界就是 **78.6432 μs**，还未计入启动、跳延迟或仲裁。
- V3 返回的总时间却是 **8.90435 μs**。

这不是“解析模型与仿真存在误差”的普通校准问题，而是违反同一模型内的资源下界。依赖该耗时的方案排序、σ 校准残差、收益结论均需重新评估。

修正方向：保留完整链路忙时，在合法依赖图上计算重叠；至少保证总耗时不小于实际计算资源忙时和每条物理链路的累计字节/BW。简单截断到下界只能临时防止非法数值，不能替代正确的流水建模。

## 2. 严重：切分对应的通信张量不匹配

论文 §4.1 / Figure 5（PDF 第 5–6 页）定义 I 为 M×K、W 为 K×N、O 为 M×N。切 M 对应 AG(W)，切 N 对应 AG(I)。

**TP1D：M/N 对应张量反了。**

`python/mesh_overlap_v3.py:2397`、`:2842` 及旧模板 `:1170` 附近均使用 M→MK、N→KN，而论文要求 M→KN、N→MK。

例如 M=256、N=4096、K=1024、每元素 2 bytes：

| 切分 | 论文所需完整通信张量大小 | V3 模板使用的大小 |
| --- | ---: | ---: |
| M | KN×2 = 8,388,608 bytes | MK×2 = 524,288 bytes |
| N | MK×2 = 524,288 bytes | KN×2 = 8,388,608 bytes |

这是通信张量大小的比较，不是已经计入所有转发后的每 die 字节数。此例中的带宽相关成本基础相差 16 倍，会直接改变切分选择。

**TP2D：IS/WS 的输入与输出张量因素也不匹配。**

`python/mesh_overlap_v3.py:2249` 的 `_axis_phase_specs` 中：

| 分区/dataflow | 论文通信张量 | 当前代码字节表达式的矩阵因素 |
| --- | --- | --- |
| k+n / IS | 输入 AG(I): MK；输出 RS(O): MN | 输入 AG: MN；输出 RS: KN |
| m+k / WS | 输入 AG(W): KN；输出 RS(O): MN | 输入 AG: MN；输出 RS: MK |

表中仅比较张量的 M/N/K 因素；完整修复还必须重新推导每轴的 shard 大小、驻留数据和规约归属，不能只机械替换几个乘数。

**版本例外：** `python/mesh_overlap_v4.py:217` 明确认识到了 TP1D M/N 问题；`generate_v4_v1.py:197` 对带宽时间按比例修正，并另算一维流水时间。但它没有重建消息和缓冲/反压计算，也没有修正 TP2D。当前 `v4.py:268` 和 `v4_tuned.py:196` 直接调用 V3 evaluator，没有应用这段修正。因此不能笼统说“V4 已修复”。

## 3. 严重：ε 的 S 与实际流水单位脱钩

论文 Table 1（PDF 第 5 页）要求 ε 的流水单位为整个 slice（λ=1）；只有完整的 partial collective 完成后，才能运行依赖它的计算。ρ/π 才允许按 rank shard 细化为 slice/P。

`python/mesh_overlap_v3.py:3082` 将 TP2D 的流水单元数设为 `max(S, gemm_tiles)`；TP1D Φ=2 在 `:2582` 附近采用相同方式。随后 `_pipeline_plan` 把通信时间平均分到这些 GEMM tile 上，实际上允许 ε 在 collective 未完成时启动其内部 tile。

已运行反例：2×2 Mesh，M=256、N=4096、K=1024，OS，ε/ε，tile=128，S=1：

- 计算时间 4.45217 μs；输入集合通信时间 2.30315 μs。
- 按论文 ε 的单 slice 依赖，本例需要先完成集合通信，再计算，合计约 **6.75533 μs**。
- 模型却返回 **4.52415 μs**。

修正方向：分别表达 collective slice、rank shard 与 PE 内部 tile。PE 分块可以改变效率，但不能无条件改变 ε 的外部就绪粒度。两轴混合机制还需要明确块之间的对应关系。

## 4. 候选空间与 Table 2 不一致

论文 Table 2（PDF 第 6 页）中，1D Σ 的 collective 只有一个机制选择，Φring/Φgrid × ρ/π/ε 共六种结构；2D Σ 才是两轴九种机制组合。

- `python/mesh_overlap_v3.py:2192` 又给 TP1D Φ=2 加入六种混合机制对。对固定 M 切分，2×2 上实际得到 **12 种结构**，不是论文的 6 种。这可以作为设计扩展，但需要论文明确描述，不能视为已有定义的等价枚举。
- 论文 Φring 是 Hamiltonian 闭环，ρ 在环上旋转。`python/mesh_overlap_v3.py:2793` 和 `:2842` 却显式删除回绕边，走 Hamiltonian 开链。3×3 不存在论文所需的 Hamiltonian cycle，V3 仍生成 Φ=1、ρ 候选；实际探针得到 3×3 上 10 种结构，其中一种就是此开链候选。
- 论文 Φgrid、ρ 是两级 brigade，XY/YX 并行。当前 `_tp1d_phi2_phase_specs` 对 AG 固定 Y→X 分阶段，方向交换只是另选 orientation，并非实现并行的两套传播。
- C11 `c/src/swizzle.c:389` 附近和 MLIR `mlir/SwizzlePasses.cpp:302` 的 TP2D 搜索仅包含 ε/ε、π/π，没有 Python V3 的九种组合。因此三种语言实现不能作为同一搜索空间的相互验证。

## 5. 调度参数、通信语义与可行性约束不完整

论文 §4.1 的参数是 `Σ=(Σcomp,Σcomm)`、`g=(d,S,B)` 和每流缓冲数 `b≥2`；二维轴各自拥有数值参数。§4.2 还要求整除、最小 PE tile、驻留数据和流式缓冲的容量检查。

当前 `python/mesh_overlap_v3.py:165` / `:218` 中：

- `Sigma` 只区分 TP1D/TP2D/EP，未显式表达 Σcomm；有 `collective_kind`，但并未完整参与所有路径。
- TP2D `_axis_phase_specs` 始终给 IS/WS 输出 ReduceScatter，不读取请求的 ALL_REDUCE。实际把同一用例从 REDUCE_SCATTER 改成 ALL_REDUCE，时间、通信字节、sync_count 完全相同。
- `split_dim` 表达空间切分，未独立搜索论文的时间切片维 d；只有一个 `tile` 和一个共享 `slices`，没有独立的 dA/dB、SA/SB 和缓冲数 b。
- `_slice_options`（`:852`）枚举 1/2/4/8/16；非 ε 组合通常固定 S=1，粒度由 tile 间接控制，不能直接对应论文统一的 λ 与 S 定义。
- SRAM 检查（`:1625` 附近）主要是 `2 * tile_bytes`，不随 S、机制或 b 改变。这里的 `link_buffer_bytes` 是网络 credit/backpressure 参数，不是论文的每条通信流缓冲个数 b。
- 代码使用 ceil_div 或浮点分片，未实现论文描述的分区整除与最小 PE tile 过滤。若打算支持 padding/尾块，应把额外 FLOPs、存储和传输成本纳入模型。

EP 方面，`generate_v3_v3_ep2d.py:167` 将 Dispatch 通信时间与 TP2D GEMM 时间串行相加；不是论文第 7 页所述 expert-axis A2A 与另一轴 TP 通信的联合模型。`v4.py:192` 也跳过 EP 的下界校准，未实现 Table 3 的个性化 A2A 下界。

## 6. 搜索流程只覆盖论文的部分第一阶段

论文 §4.2（PDF 第 6–9 页）包含三个阶段：

1. 对具体 Σ 做可行性与 LB 剪枝，计算效率 uPE 来自离线 profiler。
2. 对 (Φ,M) 用统一流水模型评估；以 Δorder 的上下界构成 JLB/JUB，并与可行 incumbent 做区间剪枝。
3. 用 Slo、Sbal、S* 求连续最优，检查相邻合法 S，选择 d，并逐步增加 b；提供 latency、throughput、memory/Pareto 目标。

代码对应情况：

- `v4.py:106` 的下界只分 1D/2D 两类，使用排序后的 M/N/K 和峰值算力；不是逐个 Σcomp/Σcomm 和实际 uPE 的 LB。
- `v4.py:208` 枚举全部 V3 具体候选；`:248` 只按保留的 σ 类别过滤，内部继续穷举。
- `mesh_overlap_v3.py:3258` 的主优化器完整评估候选；没有论文的 JLB/JUB、Δorder 区间剪枝或闭式 S 细化。
- `_eta`（`:840`）明确是启发式效率公式，并非 profiler 数据。
- V3 / tuned 使用额外复杂度和端口利用率惩罚；`v4.py` 改按 `total_time_s` 排序。论文明确的吞吐目标、内存目标和时间-内存 Pareto 集未落实。
- `v4_tuned.py:177` 为对照实验先完整评估各 profile，再比较剪枝后的结果；这条实验路径本身也不能用来证明在线搜索减少了实际评价次数。

`mesh_overlap_v4.py` 中的 P1/P2/P× 等解释性阈值与论文部分公式有对应关系，但它是早期 coarse helper，不能据此判定三级搜索已完成。

## 7. 现有结果不能证明论文的剪枝效率和端到端收益

读取 `outputs/v4-tunedoutput-reviewed/v4-tuned-report.yaml:118` 并核对对应 CSV 后：

| 指标 | 已有报告 |
| --- | ---: |
| TP 场景数 | 351 |
| 全候选数 | 351,480 |
| 保留候选数 | 351,480 |
| 剪枝数 / 剪枝率 | 0 / 0% |
| Top1 / Top5 重合率 | 100% / 100% |
| 训练集最大相对残差 | 86.43576 |
| 报告中的下界冲突点数 | 4 |

报告 `:81` 已正确注明这是全量搜索自洽率，不是有效剪枝命中率。训练/验证拆分是有的，但默认参考来自 V3 解析模型，不是仿真测量；最大残差对应约 87.44 倍 LB 的保留门槛，导致此数据集没有实际剪掉候选。早期 `v4-1output` 报告同样是零剪枝。

论文第 6 页声称把每个 GEMM 的 10³–10⁴ 次评价缩减至十余次，本目录现有数据不支持该结论。应补充真实的分阶段候选数、评价次数、搜索墙钟时间、对完整搜索的质量差距，以及独立仿真校准与验证。

论文 §7.1（PDF 第 11 页）描述 WaferAI-SIM 上的编译执行与细粒度通信建模；§7.5（第 13 页）的 2.98×/3.18×/1.87× 是联合软件硬件优化的端到端收益。当前子项目提供解析估算，不具备单独复现这些结果的证据链。即使模型名称、矩阵尺寸或部分 D2D 参数相同，也不能把结果视为同一实验。

## 8. 编译执行和测试边界

`mlir/SwizzleDialect.td` 使用属性表示 mesh/fusion/edge，没有张量 SSA operands/results；`mlir/SwizzlePasses.cpp:360` 附近把候选决策写回属性，没有把计划 lowering 到 DMA、wait/notify 或设备程序。Python 的 schedule 是描述性事件列表；例如 `_tp2d_schedule` 最多显示 4 个 slice / 64 个事件，而成本函数不执行这些事件来获得时间。项目 README 第 224、239 行已说明这些边界。

本次验证：

- `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s Mesh-Overlap-Scheduler/python -p 'test_*.py' -v`：**10/10 通过**。
- CMake 在 `/tmp/mesh-review-c-build` 构建 C11 demo，编译及运行成功。
- MLIR 只做静态审阅，未重新构建。
- 运行了通信量、候选结构、S=1、物理链路下界、RS/AR 差异探针；关键数值记录于上文。
- 没有重跑整个参数 sweep 或论文端到端仿真。

通过的测试导入 `mesh_overlap` 和 `swizzle_proto`，没有直接覆盖独立的 `mesh_overlap_v3` 与 V4 搜索入口。因此旧测试通过不能验证上述路径。尤其旧测试明确要求 3×3 上所有候选都是 Φ=2，而 V3 已允许 Φ=1 的 ρ，版本间语义已分叉。

## 建议修正顺序

1. **先修正确性：** 通信张量与规约语义、ρ 资源忙时下界、ε 整片依赖。补不对称 M/N/K 与非方形 Mesh 的验证，以及所有候选的物理下界检查。
2. **再统一参数与合法空间：** 显式 Σcomp/Σcomm、切片维 d、每轴 S/B、缓冲 b；确定开链和 TP1D 混合机制是删除还是作为论文扩展。
3. **补全 §4.2 搜索：** 统一流水模型、区间剪枝、闭式参数细化和目标选择；用仿真校准效率与误差，不用存在资源下界冲突的 V3 输出校准。
4. **建立证据链：** 参数化计划→可执行程序→独立仿真→全量搜索对照→论文图表，区分解析估算、仿真测量与硬件测量。

当前适合将该项目描述为“Mesh Overlap Schedule 的探索性解析原型，覆盖部分设计空间与初步下界搜索”。若要称为当前 WiGHT 第 4 节的实现，以上正确性和搜索流程差异需要先解决。

## 关键反例复现

在 `/workspace` 执行以下只读探针即可复现最严重的链路下界冲突和 ε 的 S=1 问题：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import sys
from collections import Counter
sys.path.insert(0, 'Mesh-Overlap-Scheduler/python')
import mesh_overlap_v3 as v

mesh = v.Mesh(4, 4, link_bw=1e11)
w = v.Workload('rho_bound', v.Sigma.TP1D, 2048, 2048, 2048,
               split_dim='m')
c = v.Candidate(1, v.Mu.RHO, None, 'm', 128, 1)
inputs, outputs, *_ = v._tp1d_phi1_rho_flows(mesh, w, c)
loads = Counter()
for message in inputs + outputs:
    path = mesh.route(message.src, message.dst)
    for link in zip(path, path[1:]):
        loads[link] += message.nbytes
p = v.evaluate_candidate_v3(mesh, w, c)
print('rho link lower bound / total (us):',
      max(loads.values()) / mesh.link_bw * 1e6, p.total_time_s * 1e6)

mesh = v.Mesh(2, 2)
w = v.Workload('epsilon_s1', v.Sigma.TP2D, 256, 4096, 1024,
               dataflow=v.Dataflow.OS)
c = v.Candidate(2, v.Mu.EPSILON, v.Mu.EPSILON, 'm+n', 128, 1)
p = v.evaluate_candidate_v3(mesh, w, c)
print('epsilon S=1 dependency time / total (us):',
      (p.compute_time_s + p.communication_time_s) * 1e6,
      p.total_time_s * 1e6)
PY
```

预期输出约为 `78.6432 / 8.90435` 与 `6.75533 / 4.52415`。本次只新增审阅报告，没有修改实现或重写现有实验结果。
