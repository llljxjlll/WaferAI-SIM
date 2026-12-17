# H1024 资源重放端到端实验（TP≥2）

训练、prefill、decode 的 dense TP 与每个 expert TP 组均 ≥2，全部配置重新搜索。

本轮重新搜索六模型 × SS/LS × 训练/prefill/decode 的部署，base/W 各自优化。每种训练、完整 PD 推理各 12 场景。数据来自新部署配置，未套用 exp1 的加速比。

硬件：每 die 1024 TFLOP/s，4×4 core；NoC/DTE 每 core/link 256/256 GB/s，SRAM 每 core 1000 GB/s。HBM 64 GiB/die、1.024 TB/s/die。

原 `../res` 和 `results_ideal_legacy/` 使用不同硬件和理想重叠公式。新旧结果不构成固定硬件的算法消融。

## 算子与系统计费

- HBM 初始 operand 分片读入和 output 分片写回在 GEMM 重叠区外计费一次，不假设跨 GEMM 权重缓存。
- Sigma/orientation 约束权重、输入和输出拥有者；局部 shape 推导核内 m/n 数据流，再比较共享核、静态分组和 phase-switch 资源时间。
- W 结合数值 mesh schedule、物理 D2D 链路及 NoC/DTE/SRAM 竞争；保留串行执行候选。base 独立选择串行映射。
- expert fwd/dX/recompute 边界附着 EP dispatch/combine；TP/EP 并发路由一起累计，每 slot 预留 EP buffering，外部不重复添加 A2A。dW 不附着 EP。
- attention/MLA 保留真实 per-head 形状与 streaming HBM，没有附着 collective 时两侧服务时间相同。
- 完整训练步计入 pipeline bubble、DP 和 optimizer；PD 容量取 P、511 次 D、KV 的瓶颈，输出 512 token，保留 25% KV 带宽和 80% 容量余量。

## 结果

### 训练

吞吐单位：valid tokens/s。system 是独立部署吞吐比；per-die GEMM 是按 W 服务时间加权、两侧 FLOP/s 各除以 stage 实例 die 数的比值（主图折线）；time-weighted GEMM 是未按 die 归一化的同一加权比（工作量相同时等于 ΣT_base/ΣT_W）；mean GEMM 是同一比值的不加权算术均值；controlled 固定 W 工作量、Sigma 与核映射。

| 模型 | 长度 | base 吞吐 | W 吞吐 | system | per-die GEMM | time-weighted GEMM | mean GEMM | controlled GEMM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama2_7b | SS | 2.803e+05 | 3.011e+05 | 1.0742 | 1.0984 | 1.0984 | 1.1291 | 1.1291 |
| llama2_7b | LS | 1.105e+05 | 1.149e+05 | 1.0392 | 1.0607 | 1.0607 | 1.0883 | 1.1381 |
| llama3_8b | SS | 2.605e+05 | 2.742e+05 | 1.0524 | 1.0708 | 1.0708 | 1.1059 | 1.1059 |
| llama3_8b | LS | 1.07e+05 | 1.114e+05 | 1.0411 | 0.9557 | 1.9114 | 1.8209 | 1.1868 |
| gpt3_175b | SS | 2.387e+04 | 2.634e+04 | 1.1038 | 0.9703 | 4.3662 | 4.3266 | 1.2972 |
| gpt3_175b | LS | 1.554e+04 | 1.772e+04 | 1.1405 | 1.0780 | 2.4255 | 2.4318 | 1.3310 |
| llama3_1_405b | SS | 2.029e+04 | 2.387e+04 | 1.1768 | 1.1963 | 1.1963 | 1.1016 | 1.1016 |
| llama3_1_405b | LS | 1.608e+04 | 1.832e+04 | 1.1392 | 1.2119 | 1.2119 | 1.2227 | 1.2243 |
| mixtral_8x7b | SS | 1.386e+05 | 1.475e+05 | 1.0643 | 1.0677 | 1.0677 | 1.0958 | 1.1018 |
| mixtral_8x7b | LS | 8.419e+04 | 8.739e+04 | 1.0381 | 1.0550 | 1.0550 | 1.0969 | 1.1031 |
| deepseek_v3 | SS | 6.439e+04 | 6.616e+04 | 1.0275 | 1.0357 | 1.0357 | 1.1105 | 1.1118 |
| deepseek_v3 | LS | 5.31e+04 | 5.433e+04 | 1.0233 | 1.0481 | 1.0481 | 1.1162 | 1.1201 |

### 完整 PD 推理

吞吐单位：output tokens/s。system 是独立部署吞吐比；per-die GEMM 是按 W 服务时间加权、两侧 FLOP/s 各除以 stage 实例 die 数的比值（主图折线）；time-weighted GEMM 是未按 die 归一化的同一加权比（工作量相同时等于 ΣT_base/ΣT_W）；mean GEMM 是同一比值的不加权算术均值；controlled 固定 W 工作量、Sigma 与核映射。

| 模型 | 长度 | base 吞吐 | W 吞吐 | system | per-die GEMM | time-weighted GEMM | mean GEMM | controlled GEMM |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama2_7b | SS | 1.188e+04 | 1.188e+04 | 1.0000 | 0.9777 | 0.9777 | 0.9763 | 1.0124 |
| llama2_7b | LS | 794.1 | 799.9 | 1.0073 | 1.4223 | 0.7140 | 0.8144 | 1.0850 |
| llama3_8b | SS | 1.186e+04 | 1.186e+04 | 1.0001 | 0.9719 | 0.9719 | 0.9629 | 1.0121 |
| llama3_8b | LS | 791.6 | 791.6 | 1.0000 | 1.1517 | 1.1517 | 1.0760 | 1.0760 |
| gpt3_175b | SS | 721.9 | 723.7 | 1.0025 | 1.1246 | 1.1246 | 1.0542 | 1.0542 |
| gpt3_175b | LS | 43.63 | 43.65 | 1.0004 | 1.2851 | 1.2851 | 1.1266 | 1.1266 |
| llama3_1_405b | SS | 288.6 | 289.4 | 1.0026 | 1.1586 | 1.1586 | 1.0503 | 1.0503 |
| llama3_1_405b | LS | 20.12 | 20.13 | 1.0002 | 1.2809 | 1.2809 | 1.0997 | 1.1222 |
| mixtral_8x7b | SS | 1.018e+04 | 1.018e+04 | 1.0000 | 0.9583 | 0.9583 | 0.9893 | 1.0178 |
| mixtral_8x7b | LS | 700.8 | 700.9 | 1.0002 | 0.6582 | 1.2745 | 1.3790 | 1.0599 |
| deepseek_v3 | SS | 377.1 | 377.1 | 1.0001 | 1.0004 | 1.0004 | 1.0018 | 1.0018 |
| deepseek_v3 | LS | 115.6 | 115.6 | 1.0000 | 1.0106 | 1.0106 | 1.0266 | 1.0281 |

## 验证与边界

端到端审计通过：72 份独立配置，12 个训练和 12 个完整推理场景。逐 GEMM 检查 HBM 单次计费、串行阶段、物理路由和资源下界，配置与输入摘要保存在 `results/resolved_inputs.json`。

外层 DP 的最优性限定于配置的 batch 菜单、矩形摆放域、布局状态和返回的算子候选。核内最小体积模板、聚合 max-min 重放和 EP 均匀切片包络均是未校准解析假设；每 core live set、逐包到达/反压及完整资源 DAG 未独立证明或仿真。

decode 用末尾上下文的服务时间外推全部步骤；容量余量不是排队模型，未验证 p95/p99 SLO。独立部署吞吐比不受单算子固定两阶段的重叠上限约束。

主图：[训练](../figures/training_e2e.svg)、[完整推理](../figures/inference_request_e2e.svg)。详细指标：[summary.csv](../results/summary.csv)、[stage 分解](../results/stage_breakdowns.csv)、[逐 GEMM](../results/gemm_operator_speedups.csv)。
