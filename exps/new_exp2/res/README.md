# 固定资源预算下的最优 GEMM–submesh 配对

便于阅读的阵列表见 [optimal_submeshes.md](optimal_submeshes.md)。

主要结果见 [optimal_submeshes.csv](optimal_submeshes.csv)：每行是一种模型、SS/LS、训练/prefill/decode 场景，给出 config_W* 的父阵列、dense TP、`EP_expert_TP`（列表元素为 `[EP度, expert TP度]`）、batch、DP/PP、副本和预算。

- [case_mesh_configs.csv](case_mesh_configs.csv)：每完整场景一个父阵列。
- [optimal_configs.csv](optimal_configs.csv)：config_base*、config_W* 独立优化后的全部 72 份配置摘要。
- [all_gemm_submesh_pairs.csv](all_gemm_submesh_pairs.csv)：每场景每有效 M/N/K 一种代表配对，分别记录 TP/EP 形状、die 数、最大 hop。
- [submesh_options_per_gemm.csv](submesh_options_per_gemm.csv)：核对每个 GEMM 只有一个代表。
- [all_gemm_submesh_pairs.jsonl](all_gemm_submesh_pairs.jsonl)：代表配对完整信息及全轨迹覆盖。
- [all_deployment_gemm_submesh_pairs.jsonl](all_deployment_gemm_submesh_pairs.jsonl)：base/W 代表实例的完整算子轨迹；训练包含全部 DP 副本和 PP stage。
- [pd_deployments.json](pd_deployments.json)：共享预算下 P/D 全部副本的物理位置、batch、服务容量和 SLO 服务时间检查。
- 每场景 `<model>/<phase>_<SS或LS>_s<输入长度>/` 中，`config_base_star.json` / `config_W_star.json` 是逐层全局 Σ，`topologies.json` 提供所有 die 对的 hop 和路径，含 EP–TP 嵌套的跨 hop 组。
- [validation.json](validation.json)、[unit_tests.log](unit_tests.log)、[resolved_inputs.json](resolved_inputs.json)：审计、测试与固定输入/源码摘要。
- [figures/gemm_submesh_scatter.png](figures/gemm_submesh_scatter.png)：训练/prefill/decode 的 GEMM FLOPs–TP/EP die 数散点图。

推理 config 描述一个实际位置的代表实例，fleet 内所有副本使用相同 Σ；独立 serving replicas 不混作模型 DP。最优 P、D 通过联合容量目标选出，不能分别解释为各阶段的最小延迟解。base/W 可采用不同 batch，应比较同预算的联合 requests/s，不能将两份阶段时间直接相除作为加速比。

训练固定 global batch=1024，wafer 预算为 1/1/2/4/1/6；推理共享预算为 1/1/1/2/1/2。SS/LS 输入长度为 2048/32768，输出 512 token；decode 按上下文 2559/33279 核算完整生成末尾，prefill 的 KV 也在 handoff 前计入驻留。配置与搜索域、KV 路由和带宽分配见 [../README.md](../README.md)。

这是解析模型和明确有限搜索域中的最优值，不调用仿真器。推理是服务时间约束下的稳态容量代理，未验证排队或 p95/p99 SLO。超过模型原生上下文的 LS 仅作数学形状扩展。旧无预算延迟目标实验保存在 [../res_latency_only](../res_latency_only/)。
