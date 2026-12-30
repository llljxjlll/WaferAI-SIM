# P0 基准与原失败签名

下面的命令使用归一化的仓库相对路径。受管工具入口从对应的开发或独立源码根执行。原始绝对 argv、嵌套工作目录、逐次输入和退出状态按[原件索引](reproduction.md)核对。

## B05 · 单 Die 双缓冲

开发与独立均实跑 `tools/test.sh dev program_p8_double_buffer_runtime`，退出链为受管入口 1、CTest 8、仿真 1。CTest 在 `build-wafer-dev/program-runtime-ctest` 启动 Python runner `llm/test/isa/run_p8_double_buffer_program.py`，绑定对应构建的 `npusim` 与 `npusim_program_fixture`，读取同目录的 `p8_double_buffer_oracle.json`、`p8_double_buffer_hardware.json`，以及 `llm/test/sram/simulation.json` 与 `llm/test/default/mapping.spec`。8 KiB SRAM、4 banks、64 B interleave、行为 HBM2、周期 NoC，开发和独立构建配置指纹分别为 `739512f7bef08407`、`3c62dabbc067e718`。

两次在 Core 0 首个 `Matmul_f`、1805 ns 报 SystemC E549，绝对 SRAM 地址范围越界或跨区。日志有装载与首次 Matmul 前的执行证据。具体违规操作数、输出数据和保护区、搬运与计算重叠、缓冲复用、Token 与排空均无完整验证。两次正式运行的临时 NPUP、探针、内层仿真 argv、临时 cwd 和 Trace 均缺。旧候选中的留证仅可用于定位同类失败。

开发与独立的 `tools/test.sh dev program_p8_double_buffer_runner_selftest` 均退出 0。这条注册通过 `--selftest --oracle` 检查 runner 和 Oracle，真实仿真证据来自上一段的 runtime。

## B07 · 跨 Die 混合拥塞

原受管入口为 `tools/run.sh dev --timeout 3600 -- python3 -B <launcher> v5_report.md`，两次退出 1。严格轮只绑定受管构建和沙箱目录，再走原脚本的整体验收。采集轮保留 per-case 输出，记录失败后继续收集。原 `llm/test/d2d_link/mixed_noc_congestion_v5/run_experiment.py` 在各轮沙箱 `work/` 以 `npusim --workload-config <case> --hardware-config <case> --simulation-config <sim> --mapping-config <map>` 运行。场景使用该实验的 `workload/{shared,disjoint}.json` 和 `hardware/{shared,disjoint}.json`，共用 `llm/test/noc_congestion/sim/sim_cycle.json` 与 `llm/test/noc_congestion/mapping/identity.spec`，使用 Legacy Workload、周期 NoC 和多端口 D2D。构建配置指纹 `1109cc26d207c833`，Python、SystemC 与受管仿真器随对应构建及 manifest 绑定。最终采集器有副本，运行时未记录其摘要，严格轮的启动器精确字节也未留存。

采集轮 shared 和 disjoint 各两次，四个仿真进程均退出 0，各自重复一致。跨 Die 完成由 348 拍增至 398 拍，差 50 拍（100 ns）。DATA 有向链路最大负载由 32 增至 64，原理想服务差为 32 拍，原门仍是 32 ± 4 拍。多出的 18 拍超门，严格轮与独立离线复判均在原容量容差断言失败。保留包级完整性、分片和排空统计的局部证据。18 拍逐包归因未完成，模型数值、异步 DTE、可比外存量与 Collective 卸载另需证据。隔离夹具和不同候选的运行另有身份。

## B09 · Dense 前向

开发两次与独立一次均走 `tools/test.sh dev stage2_dense_forward_tp1_runtime`，受管入口 1、CTest 8。CTest 从各自源码根以 `cmake -E env` 绑定 `PYTHONPATH`，调用 `python3 -B llm/test/frontend/integration/run_stage2_dense_forward.py --tp-degree 1`。runner 参数绑定 `npusim`、`npusim_program_finalizer` 与作为 resolver 的 `npusim_program_io_selftest`，使用 `llm/test/sram/simulation.json`、`build-wafer-dev/program-runtime-ctest` 与 300 秒参数。前端生成确定性 case 和 Linked Manifest，硬件由 NUMA 配置派生为每核 64 KiB、五段 SRAM 区，使用行为 HBM2、周期 NoC、派生映射和 timing Program IO。构建配置指纹同 B05。

三条正式记录均在仿真后生成 `Stage2DenseForwardRuntimeReport` 时，因 `stage2_dense_forward_runtime_report.artifact` 冻结 tuple 不匹配抛出 SchemaError。逐次原 NPUP、真实 tuple、内层报告和 Trace 未随开发两次正式运行保留。开发 manifest 没有逐项输入摘要，三个工具由 runner 路径与构建收据间接绑定。冻结期望摘要的原 NPUP 和生成来源仍缺。

同基线独立诊断在自己的 `work/` 留下两份 22258 B NPUP、完整诊断 argv、Linked Manifest、Program IO、Finalizer 报告、配置、输出日志及 889 事件 Trace。两份 NPUP 相同，实际 SHA-256 为 `840c1a891a8ce7e7ba7c4b0da72f4f5c7254a728b9b579261ccd2378c2196a83`，冻结值为 `308152e15697e45329660c160a3428a809015e408079019693e8d7c7d4d3fbad`，其余六项一致。诊断支持 timing marker、DONE 和局部探针。完整模型数值、跨 rank 流量和通过态报告尚缺。TP2 独立复验尚缺，开发在 Finalizer 前的静态契约失败（DAG 176/160、记录 542/510、地址 836/804、DTE_ISSUE 24/8、DTE_WAIT 32/16），未进入仿真。TP4 缺同版证据。

## B01–B13

| 编号 | 入口或资产 | 本版可核结果与缺口 |
| --- | --- | --- |
| B01 单核 GEMM | `llm/src/prims/comp_prims/matmul_forward.cpp` | 有实现入口及 B05 首个算子失败点，最小独立数值和时序基准缺证 |
| B02 SRAM | `sram_r0_selftest` 至 `sram_r6_selftest` | 同版 `sram_r6_selftest` 段错误，见 `evidence/bench-support/b02-r6/`；其余子项与 Bank/容量矩阵未汇总 |
| B03 HBM | `hbm_r0_selftest` 至 `hbm_r4_selftest` | 同版开发 `hbm_r4_selftest` 通过，见 `evidence/bench-support/b03-r4/`；完整并发、路径和排空矩阵缺证 |
| B04 P2P | `program_p5_endpoint_runtime_base`、`program_p5_endpoint_runtime_bounded` | Base 开发与独立通过，4 KiB 保护区零字节；bounded 有同版开发通过，见 `evidence/bench-support/b04-bounded/` |
| B05 双缓冲 | `program_p8_double_buffer_runtime` | 开发与独立真实运行同点 E549，runner 自测通过；DTE 集成与端到端成功缺证 |
| B06 片内 NoC | `llm/test/noc_congestion/run_test_noc_congestion.py` | 有入口，独立吞吐和排队基准缺同版证据 |
| B07 混合拥塞 | `llm/test/d2d_link/mixed_noc_congestion_v5/run_experiment.py` | 原门失败，50 对 32 ± 4 拍 |
| B08 Collective | `program_p6_collective_runtime_matrix`、`program_p7_accelerated_32k_runtime_matrix`、`program_p8_program_b_runtime` | 有入口，广播、归约、同步和卸载矩阵缺同版执行收据 |
| B09 Dense | `stage2_dense_forward_tp1_runtime` 及 TP2、TP4 变体 | TP1 仿真后工件门失败，TP2 静态失败，TP4 缺证 |
| B10 Swizzle | `swizzle_runtime_comparison`、`swizzle_scale_runtime_comparison` | 有比较入口；可强制的正式运行入口、同版独立复验与收益证据待后续 |
| B11 D2D 多端口 | `llm/test/d2d_link/run_test_d2d_v5.py` | 有入口，V5-d 共享链路组、V5-e 最小割、V5-f 动态选择与释放及 Program 生命周期矩阵缺证 |
| B12 片内优化 | `run_intra_die_performance.py`、`run_intra_die_split_k.py` | 同版正式受管运行以每 Die 16 核进入 baseline 的 `npusim`，报 SystemC E546（`sc_start called after sc_stop has been called`），受管入口与目标均退出 1。首次触发 `sc_stop` 的原因和完整子进程日志缺失，AUTO 未执行，周期和收益缺证。原件见 `evidence/bench-support/b12-16core/`。 |
| B13 跨层消融 | `run_intra_die_ablation.py` | 已有同版正式受管绑定。A00 在编译返回后、Finalizer 和仿真之前首报 `request.profile_id: does not select exactly one linked profile`，受管入口与目标均退出 1。A01、A10、A11 未启动，四格通过、预测排序和交互缺证。原件见 `evidence/bench-support/b13-ablation/`。历史 OFF/AUTO 保留供回查，[新实验 B](experiments.md)仍按自己的固定策略和独立准入执行。 |

Swizzle 正式入口、截止逻辑、B07 逐包归因及完整矩阵均后移。
