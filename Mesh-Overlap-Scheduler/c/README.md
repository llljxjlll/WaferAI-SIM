# C 图接口

`include/swizzle.h` 保留 FusionOp/IR0/IR1/Plan/Graph 接口。计划增加显式 Σcomm、每轴 d/S/B/b、首尾和顺序等待、分区/重叠剪枝计数。Σcomp 用现有 TP1D 切分维或 TP2D dataflow 表示。EP 必须提供 `experts`。

搜索和代价统一调用 `../python/paper_scheduler.py`。不再使用旧 C 教学代价模型。适配器用匿名临时文件传 JSON，再以 POSIX fork/exec 调用 Python；不使用 shell。Python 或计划校验失败时返回 0，不回退到旧公式。

需要 Linux/WSL 等 POSIX 环境、Python ≥3.10、CMake 和 C11 编译器。从仓库根目录运行：

```bash
cmake -S Mesh-Overlap-Scheduler/c -B /tmp/mesh-paper-c-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mesh-paper-c-build -j2
/tmp/mesh-paper-c-build/swizzle_c_demo
```

CMake 固定 Python 解释器和搜索器绝对路径。移动项目后需要重新配置。示例容量改为 256 MiB/die，因为当前可行性检查同时计入驻留张量、PE scratch 和流式缓冲；它是示例参数。

1D 只选单一机制，2D 使用九种机制组合和两种方向；`kind=GEMM_AR` / `sigma_comm=bottom` 保留 AR 语义。`max_slices/max_buffers` 可配置数值搜索域。整个 Python API 还支持吞吐、内存和 Pareto；当前 C 图优化接口选择延迟目标。
