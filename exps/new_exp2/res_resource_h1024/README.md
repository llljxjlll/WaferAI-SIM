# H1024 资源重放部署结果

部署审计通过：36 场景、72 配置；输入摘要 `3d198a1b5e2336bfee39`。

- [最优阵列](optimal_submeshes.md)、[base/W 配置索引](optimal_configs.csv)。
- [联合 PD](pd_deployments.json)、[资源与几何审计](validation.json)、[源码和硬件](resolved_inputs.json)。
- [端到端结果与主图](../exp2/README.md)。
- [EP 方向补丁下的 dense 兼容复用记录](dense_ep_route_compatibility.json)。
- [训练执行级并行记录](parallel_training_execution.json)。

本轮使用 1024 TFLOP/s/die 和共享的 NoC/DTE/SRAM 模型，并单独计入 HBM。旧 `../res/` 使用不同硬件和理想重叠代价；两轮吞吐差不等于算法消融收益。
