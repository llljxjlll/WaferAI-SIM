# Mesh Overlap Scheduler：WiGHT 第 4 节

当前实现对应 `paper/main.pdf` §4.1–4.2：显式表达 Mesh Overlap Schedule，并通过分区剪枝、重叠方式区间剪枝和数值参数细化选择计划。统一实现为 `python/paper_scheduler.py`；Python 命令入口、C 图接口和 MLIR pass 使用同一个搜索器。

## 负载部署与 GEMM–submesh 配对

给定模型、阶段和硬件的部署搜索见 [DEPLOYMENT_SEARCH.md](DEPLOYMENT_SEARCH.md)。当前主实验采用固定资源预算的训练吞吐目标与共享预算的联合 PD 容量目标，配置、运行命令和最优 TP/EP 阵列见 [exps/new_exp2](../exps/new_exp2/README.md)。该部署实验不调用仿真器；逐 GEMM 的全局 Σ 和真实 EP/TP hop 路径随结果导出。

## 搜索空间

计划为 `Schedule(Structure(Σ, Φ, M), g)`，每个通信流的 `g` 包含 `(d,S,B,b)`。

| 论文参数 | 接口 | 约束 |
| --- | --- | --- |
| Σcomp、Σcomm | `Partition(sigma_comp, sigma_comm)` | `None` 表示 ⊥；明确区分 RS 和 AR |
| Φ | `Structure.phi`、`orientation` | `ring` 必须有单跳 Hamiltonian 闭环；`grid` 支持 XY/YX 方向交换 |
| M | `Structure.mechanisms` | 1D 一个机制，环/网格 × ρ/π/ε；2D 每轴一个机制，九种组合/方向 |
| d、S、B | 每流 `Granularity` | d 与空间切分独立，S 必须整除本地初始 shard；B=V/S |
| b | 每流 `Granularity.buffers` | b≥2；与 λ、V、S 一起计算通信缓冲容量 |

Figure 5 的 dense 分区共 12 个：M/N 切分各有两种额外 shard 维；K 切分有两种 RS 和一种 AR；二维 OS 一种，IS/WS 各有 RS/AR。EP 显式表示 e、e+n、e+k，并把 expert-axis A2A 和另一轴 TP 通信放在同一模型中。上游已经确定 Σ 时，可用 `fixed_partitions` 仅搜索重叠方式。

切 M 通信 W(KN)，切 N 通信 I(MK)；OS 双输入 AG；m+k 沿 M 轴 AG(W)、沿 K 轴 RS/AR(O)；k+n 沿 N 轴 AG(I)、沿 K 轴 RS/AR(O)。ρ 在环上旋转，在开放物理轴上 brigade；1D 网格 ρ 的流量模板同时使用 XY/YX 两棵传播树。π 按端点使用确定的物理路径；个性化 A2A 不合并或规约不同目的地的数据。

## 两层剪枝和参数细化

1. **分区剪枝。** 对每个具体 Σ 检查整除、最小 PE tile、驻留数据和最小流式缓冲。根据 Table 3 的物理带宽上限和 PE 效率上界求 LB，保留物理轴方向的最优下界。使用最低 LB 分区的可行种子计划建立可证明的 attainability margin；只有 LB 差于可行上界才剪枝。离线 δ 可以扩大保留门槛，未经验证的过小 δ 不会导致误剪。
2. **重叠方式区间剪枝。** 对每个 `(Φ,M)` 求 JLB：b=2 的内存估计、乐观效率和 Δorder=0 的连续/资源松弛。JUB 来自实际满足容量与依赖模型的种子计划，Jinc 为最小可行上界。按维数、compute/communication regime 载入 δΦ；当 JLB 差于 `(1+δΦ)Jinc` 时剪枝。输出逐项 trace。
3. **参数细化。** 以 Slo/Sbal/S* 闭式解和二维三个瓶颈区域的平衡点为种子，检查相邻合法 S。独立搜索每轴 d、S、b；使用有严格下界的参数区间细分验证离散最优，处理共同 SRAM、shard 对齐和非均匀 profiler 表。latency/throughput 枚举配置范围内 b；memory 按论文使用 b=2。Pareto 目标保留时间/通信缓冲的非支配解。

时间使用 Table 4 的资源忙时、首单元依赖链、暴露首尾和顺序等待。ρ/π 的 λ=1/Q，ε 的 λ=1；GEMM 的内部 tile 不能提前释放 ε 的整片输入。任何重叠都不扣除链路必须服务的忙时。网络模板累计有向物理链路字节，给出物理带宽下界。

## 运行

从整个仓库根目录执行，Python ≥3.10，仅标准库：

```bash
python3 Mesh-Overlap-Scheduler/python/mesh_overlap.py --demo
python3 Mesh-Overlap-Scheduler/python/v4.py --m 48 --n 3072 --k 192 --rows 2 --cols 3 --bandwidth 1e10 --max-slices 8
python3 Mesh-Overlap-Scheduler/python/mesh_overlap.py --max-slices 4 --max-buffers 2 --verify-exhaustive --json
python3 Mesh-Overlap-Scheduler/python/validate_paper_alignment.py
python3 -m unittest discover -s Mesh-Overlap-Scheduler/python -p 'test_*.py' -v
```

`--verify-exhaustive` 关闭两层剪枝及参数区间剪枝做独立完整枚举，并核对最优值。`--output PATH` 写出计划、配置、profile、搜索计数、逐层剪枝 trace 和验证结果。

默认数值域为 S≤256、2≤b≤4；它们是显式搜索配置，不是论文的硬限制。Python API 中 `SearchOptions(max_slices=None)` 可以搜索全部满足 PE/整除约束的 S，`max_buffers` 可设更大。最优性保证针对配置的离散域和所选解析模型。不会把小域验证解释为所有硬件参数的最优性证明。

```python
from paper_scheduler import *

w = Workload(192, 384, 768)
mesh = Mesh(2, 3)
result = optimize(w, mesh, fixed_partitions=[Partition(('m','k'), ('n',))])
print(result.best.schedule)
# 其它目标：Objective.THROUGHPUT、MEMORY（需要 time_budget_s）、PARETO
```

## 离线数据与模型边界

`Profile` 可显式载入 `pe_efficiency`、按实际 tile 形状索引的 `tile_efficiency`，以及机制 η 缩放、Ω、Ωocc、β 和非均匀延迟。`--profile file.json` 接受这些参数、分区裕量和按维数/瓶颈分类的区间裕量。默认 PE 效率=1，表示理想值；不再使用教学 η 曲线，也不读取旧 V3 输出自校准。

物理传播模板固定，顺序等待采用可检查的角落等待系数模型；b 可以吸收部分位置等待。论文未给出具体设备上的 Ω/β/Δorder 标定表，本项目不会虚构测量数据。要预测 WaferAI-SIM 或实机性能，仍需提供对应离线数据并验证系数；这里的数值最优是解析模型内的结果。C/MLIR 不生成 DMA 或 wait/notify 程序。

## C 与 MLIR

C/MLIR 通过 C 适配器调用统一 Python 搜索器，增加 Python 运行依赖；不再维护较小的独立候选空间。进程间使用结构化 JSON 输入和标量输出，通过 POSIX `exec` 启动，不经过 shell。详细说明见 [c/README.md](c/README.md) 和 [mlir/README.md](mlir/README.md)。

## 历史结果

`python/legacy/` 保存对齐前的原型和生成器。当前 `mesh_overlap_v1/v2/v3/v4.py`、`v4.py`、`v4_tuned.py` 均转发统一搜索器。旧 Python 类型接口已由显式 Σ/g 接口替代。

`outputs/v3*`、`outputs/v4*` 是历史解析结果，含审阅报告指出的问题，不能用作本实现验证或当前论文的性能证据。新的验证结果写到 `outputs/paper_alignment/`。问题原始记录见 [PAPER_ALIGNMENT_REVIEW.md](PAPER_ALIGNMENT_REVIEW.md)，修正状态见 [PAPER_ALIGNMENT_IMPLEMENTATION.md](PAPER_ALIGNMENT_IMPLEMENTATION.md)。

## 负载级部署与全局 Σ

新增 `python/run_global_sigma.py`，输入模型/阶段、硬件 JSON 和搜索域，按 `exps/new_exp1/plan/find_opt_sigma.md` 进行外层部署枚举、层内布局 DP、训练权重绑定和 PP 切分搜索。分别导出 `config_base_star` / `config_W_star`，以及含实际 EP/TP 路径和 hop 的全部 GEMM–submesh 配对；不调用仿真器。使用方式、精确保证的范围和输入假设见 [DEPLOYMENT_SEARCH.md](DEPLOYMENT_SEARCH.md)。
