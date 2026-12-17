# Exp3.1：搜索集合通信的 inter-die 消融

保留旧 `exps/exp3/exp3_1` 的全部 48 个 GEMM case，以及 120 个 GPU 实测
shape、查表数值和 kernel 执行次数。Dense 的 `gemm_rs` 仅作为兼容 case ID，
不再指定唯一的 RS 通信。Wafer 使用 `exps/new_exp1/operator_overlap` 的同一
`run_case()`，搜索计算划分、集合通信、拓扑、重叠机制和粒度，然后用同一
16 核 NoC/DTE/SRAM 模型重排候选。

## 运行

在仓库根目录执行：

```bash
PYTHONDONTWRITEBYTECODE=1 python3 exps/new_exp3/exp3_1/run_experiment.py
PYTHONDONTWRITEBYTECODE=1 python3 exps/new_exp3/exp3_1/plot_results.py \
  --results exps/new_exp3/exp3_1/results/exp3_1_results.json \
  --output-dir exps/new_exp3/exp3_1/figures
PYTHONDONTWRITEBYTECODE=1 python3 exps/new_exp3/exp3_1/plot_overview.py
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s exps/new_exp3/exp3_1/tests -v
```

默认读取旧目录的 `gpu_gemm_shapes_filled.yaml`，其中是 A100-SXM4-80GB 的
bf16 GEMM 实测值；可用 `--gpu-yaml` 指定替代数据。占位数据需要显式加
`--allow-placeholder`，输出会记录其状态。`--limit 1` 可用于单点调试。

输出包括 288 条状态记录、144 组配对比较、逐点搜索审计、GPU shape 清单、
16 张分 shape 图、4 张聚合图和一张总览图。总览保留原来的蓝/绿/橙三条线、
算子→mesh→shape 分组、按 FLOPs 排序以及 mesh 内连线方式。Dense 显示名称
改为 `GEMM + searched collective`；兼容字段 `operator_family=gemm_rs` 保留。

## 三组对照

| 曲线 | 状态 | 基线与处理组 |
| --- | --- | --- |
| native_full | W00 / W11，W00 与 C00 完全相同 | canonical 16 核 4×4 串行基线 / inter+intra 联合优化 |
| native_inter_only | C00 / C10 | 固定 canonical 16 核 4×4 数据流，关闭 / 开启 inter 重叠 |
| gpu_inter | G00 / G10 | 同一实测 kernel 分解、次数和集合通信，关闭 / 开启 inter 重叠 |

蓝线和绿线统一使用绿线原有的 C00 基线：canonical m/n 4×4 数据流与
row-major 核映射下，将独立 GEMM+本地搬运阶段与独立集合通信阶段相加。
W00 是 C00 的兼容别名，两条状态的时间、工作量、核内映射和通信元数据完全
相同，inter/intra 标志均为 false。W11 严格取 Exp1 的 `optimized_s`，C10
保持原来的 inter-only 优化时间。因此蓝线为 `C00/W11`，绿线为 `C00/C10`；
蓝绿加速比之比等于 `C10/W11`，直接表示开启 intra 后额外获得的加速。

Exp1 的 `no_overlap_s`、`speedup_vs_no_overlap` 和固定 grid+epsilon 基线
继续保存在 `audit.json` 的 wafer 字段中，作为原口径诊断值。它们不作为当前
蓝线的基线或图中加速比。与 Exp1 对齐的是相同工作负载的调度和执行时间；
当前蓝线使用共同 C00 基线，其加速比不再要求等于 Exp1 的原归一化值。
`ideal_speedup` 按共同基线除以该状态独立阶段的理想重叠时间计算；蓝线
同时包含核内实现收益，不再是纯 inter 重叠收益，也不受两阶段 2 倍上限约束。

Dense 从原始逻辑 shape 开始，按 Exp1 的 `lcm(128,D)` 统一对齐，再搜索全部
12 个计算划分；每个划分按真实张量维度派生 AG、RS、AR 或双轴组合。峰值
为 1024 TFLOP/s/die，所有比较均排除 HBM service。旧 GPU 的语义 padding
及测量 key 保持不变；结果分别记录旧 `runtime_shape` 和 wafer 的实际
`wafer_runtime_shape`，逐点审计还包含优化后的本地 shape。

当前与 Exp1 现有结果完全重合的测试点是 D=36、S=36864 下两个模型的
Attention/MLP 第二个 GEMM，共 4 点。它们的 shape、所选调度、串行时间、
优化时间、grid+epsilon 时间及审计中的两种原始加速比均以 1e-12 相对容差
检查。图中加速比另按共同 C00 基线计算。其余点使用相同函数重新搜索；
不会通过乘系数拟合 Exp1 的加速比。

C00/C10 固定 W11 的 Sigma、orientation、本地 GEMM shape、canonical m/n
4×4 数据流、row-major 核映射和全部本地工作，重新搜索 inter 调度。串行和
重叠两侧使用相同通信流，均显式计入 NoC/DTE/SRAM 资源服务。

## GPU 搜索与实测边界

GPU 只搜索现有实测 kernel 能支持的计算划分：

- `1d_ring_c_eq_d`：实测 `(M,N/D,K/D)`，执行 D 次；聚合计算为 1D K 划分，
  搜索 RS 的 M/N 输出分片、AR、合法 ring/grid 与 rho/pi/epsilon。
- `2d_row_column`：实测 `(M,N/Py,K/Px)`，执行一次；搜索对应 K/N 计算划分的
  RS+AG 或 AR+AG，以及双轴机制与粒度。orientation 固定为实测 shape 对应的 XY。
- MoE：保留 source→expert chunk 实测，gate/up 执行 `2E` 次，down 执行 E 次；
  搜索 balanced rank A2A 的合法拓扑、机制和粒度。

coarse 实测继续只用于诊断。每个候选按实测总计算时间设置等效算力后调用
同一个 `paper_scheduler.optimize()`，不会插值未实测 GEMM shape；G00/G10
严格使用相同 kernel、次数、计算时间和通信流。通信不再从历史 Exp1 的
固定效率或 overlap factor 外推。

GPU 粒度搜索是固定实测总计算时间下的解析重叠投影，未逐个实测切片 kernel
效率、kernel 启动或 NCCL 通信。其 SRAM 约束沿用 48 MiB 调度暂存预算；
这不是 A100 全部显存容量模型。Wafer 的候选重排同样是解析资源模型，
并非联合目标的全局最优证明或周期精确仿真。

## MoE 的 D 扫描

按原始 S、top-k、H、I、真实 E 保留计算总量；wafer gate/up 使用与 Exp1
相同的合并 N=2I 表示，GPU 仍是两个独立实测 GEMM。真实 E 不整除 D，故
调度器以 D 个均衡目标 rank bucket 表示通信域，保留真实 E 作为审计及 GPU
执行次数字段。每个 source/destination 的均匀流量在当前 Px×Py mesh 上
按 X-first 路由，Combine 反向，显式计入有向链路、注入/接收、转发与跳数。
不再从 D=4 的历史结果按平方根缩放通信时间。

这些 MoE 点属于均衡分数流量参考模型；`production_expert_placement_closed`
为 false，尚未证明整数专家归属、token 分派或 SRAM tile 驻留。Exp1 的 MoE
是 D=4 的 loaded placement，而这里是 D=6/9/36 的单组扫描，不能当作相同
工作负载直接比较数值；对齐的是共享评估规则和资源系数。
