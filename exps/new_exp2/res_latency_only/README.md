# 全局 Σ 部署搜索结果

已完成 48 个场景、96 份独立最优配置；主表有 545 个单一阵列代表 GEMM，完整部署轨迹有 1839 条配对。
所有结果均为解析搜索，没有调用仿真器。最优性限于配置中明确的 SPMD 拓扑与解析代价/内存模型。

本轮允许普通权重 padding，84 份最优配置选中统一实例 TP 对齐存储，其余保留精确存储。前向、dX、dW 共享物理参数形状；padding 开销计入时间、容量和同步。

| 数据 | 入口 |
|---|---|
| 每场景 base/W 最优配置概览 | [optimal_configs.csv](optimal_configs.csv) |
| 每个完整场景唯一主阵列（config_W） | [case_mesh_configs.csv](case_mesh_configs.csv) |
| 每个场景的每个 GEMM 唯一阵列 | [submesh_options_per_gemm.csv](submesh_options_per_gemm.csv) |
| 每场景时间、并行度、搜索耗时 | [index.csv](index.csv) |
| 所有 GEMM–submesh 配对摘要 | [all_gemm_submesh_pairs.csv](all_gemm_submesh_pairs.csv) |
| 配对完整元数据、Σ、布局、出现次数、部署位置 | [all_gemm_submesh_pairs.jsonl](all_gemm_submesh_pairs.jsonl) |
| 未删减的 base/W 实际部署配对 | [all_deployment_gemm_submesh_pairs.csv](all_deployment_gemm_submesh_pairs.csv) |
| Σ 选择分布 | [sigma_selection.csv](sigma_selection.csv) |
| P/D 独立资源池与 KV handoff | [pd_deployments.json](pd_deployments.json) |
| 冻结输入和源代码/模型 digest | [resolved_inputs.json](resolved_inputs.json) |
| 容量、权重绑定、路径、次数审计 | [validation.json](validation.json) |

每个 `<model>/<scenario>/` 中的 `config_base_star.json`、`config_W_star.json` 保存逐 stage、逐层的全局 Σ；
`gemm_submesh_pairs.json` 按该场景的有效 M/N/K 各取一个实际 W 代表配对；`deployment_gemm_submesh_pairs.json` 保留完整 base/W 并集。
代表选择优先 W 中出现次数最多的实际拓扑，平局按坐标/稳定 ID；不跨场景合并。主阵列是 W 实例矩形，MoE 子算子仍使用其中的 EP–TP 子组。
`benchmark_work_share_W` 汇总该形状全部实际 W 执行的权重；原 `normalized_gemm_work_share` 只描述被选记录自身在完整轨迹中的贡献。
`topologies.json` 保存真实 rank 坐标、每对 die 的 hop 和完整路径。
汇总表的 `execution_kind` 区分 learned SPMD GEMM 与按 head/query 分配的 batched attention；后者形状为每个 head 的全局矩阵，不能当作一个跨全部 die 的普通 GEMM。
本次选中配对的 EP 组最大两点距离为 6 hop。实例阵列为实际矩形，各轴不超过硬件上限；EP–TP 子组可跨 hop，请按路径重建通信。

| 模型 | 完成场景数 |
|---|---|
| deepseek_v3 | 8 |
| gpt3_175b | 8 |
| llama2_7b | 8 |
| llama3_1_405b | 8 |
| llama3_8b | 8 |
| mixtral_8x7b | 8 |

SS/LS 按论文取 2048/32768，decode batch 为 64/512。训练 global batch=4、micro-batch=1、prefill batch=1 是已记录的补充设置；论文未明确全部 batch 参数。
未限制 wafer/PP/DP 度。采用仅 PP 跨 wafer、每 stage 一张 wafer、DP 在 stage wafer 内的部署策略；wafer 数等于 PP。
因此训练最短时间的最优点可能使用较多 wafer。`summary.json` 同时保存 `resource_pareto_base/W`，便于按资源预算重跑受限搜索。
W 时间是理想重叠下界，base 时间是串行相加解析值；这里的两者比值不是实测加速比。

验证日志：[完整单元测试](unit_tests.log)、[另一硬件的 CLI 检查](custom_hardware_cli_check.log)。

复现命令见上一级 [README.md](../README.md)，详细搜索域与代价见 [DEPLOYMENT_SEARCH.md](../../../Mesh-Overlap-Scheduler/DEPLOYMENT_SEARCH.md)。

几何约束修正对照：

- [96 份配置的阵列/时间变化](geometry_comparison.csv)
- [单一阵列及尺寸限制核验](geometry_comparison.json)
- [已归档的折叠网格实验](../res_padding_folded/README.md)
