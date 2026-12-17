# 全局 Σ 部署搜索结果

已完成 48 个场景、96 份独立最优配置；合并后有 2419 条 GEMM–submesh 配对。
所有结果均为解析搜索，没有调用仿真器。最优性限于配置中明确的 SPMD 拓扑与解析代价/内存模型。

本轮允许普通权重 padding，77 份最优配置选中统一实例 TP 对齐存储，其余保留精确存储。前向、dX、dW 共享物理参数形状；padding 开销计入时间、容量和同步。

| 数据 | 入口 |
|---|---|
| 每场景 base/W 最优配置概览 | [optimal_configs.csv](optimal_configs.csv) |
| 每场景时间、并行度、搜索耗时 | [index.csv](index.csv) |
| 所有 GEMM–submesh 配对摘要 | [all_gemm_submesh_pairs.csv](all_gemm_submesh_pairs.csv) |
| 配对完整元数据、Σ、布局、出现次数、部署位置 | [all_gemm_submesh_pairs.jsonl](all_gemm_submesh_pairs.jsonl) |
| Σ 选择分布 | [sigma_selection.csv](sigma_selection.csv) |
| P/D 独立资源池与 KV handoff | [pd_deployments.json](pd_deployments.json) |
| 冻结输入和源代码/模型 digest | [resolved_inputs.json](resolved_inputs.json) |
| 容量、权重绑定、路径、次数审计 | [validation.json](validation.json) |

每个 `<model>/<scenario>/` 中的 `config_base_star.json`、`config_W_star.json` 保存逐 stage、逐层的全局 Σ；
`gemm_submesh_pairs.json` 是两者配对并集；`topologies.json` 保存真实 rank 坐标、每对 die 的 hop 和完整路径。
汇总表的 `execution_kind` 区分 learned SPMD GEMM 与按 head/query 分配的 batched attention；后者形状为每个 head 的全局矩阵，不能当作一个跨全部 die 的普通 GEMM。
本次选中配对的 EP 组最大两点距离为 10 hop。逻辑网格不是物理矩形；请按拓扑引用重建通信。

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

与原实验的对照：

- [96 份配置的时间/并行度比较](padding_comparison.csv)
- [die 组分布变化](padding_submesh_distribution.csv)
- [各模型训练/prefill/decode 的形状与配对数](gemm_counts.csv)
- [比较审计汇总](padding_comparison.json)
- [原精确权重实验](../res_no_weight_padding/README.md)
