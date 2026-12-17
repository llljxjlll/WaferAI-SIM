# swizzle MLIR pass

`--swizzle-cost-model` 从属性读取物理 Mesh 和 GEMM 分区约束，经 C 适配器调用统一的 `python/paper_scheduler.py`，执行分区剪枝、重叠方式区间剪枝和参数细化。

新增可选输入：`swizzle.mesh` 的 `max_slices/max_buffers`，`swizzle.fusion` 的 `sigma_comm/experts`。EP 必须指定专家数。方向带宽不同时仍搜索两个 orientation；参与者必须等于物理子网格大小。无可行计划会使 pass 失败。

输出 `swizzle.sigma_comp/sigma_comm`、`phi`、`mu_x/y`、`axis_order` 和每轴 `d_x/y`、`slices_x/y`、`block_bytes_x/y`、`buffers_x/y`；同时保存资源忙时、首尾、顺序等待、容量及两层剪枝计数。单轴计划不伪造第二个机制。

需要 MLIR 14 开发包、CMake、POSIX 环境和 Python ≥3.10。从仓库根目录构建：

```bash
cmake -S Mesh-Overlap-Scheduler/mlir -B /tmp/mesh-paper-mlir-build \
  -DMLIR_DIR=/usr/lib/llvm-14/lib/cmake/mlir
cmake --build /tmp/mesh-paper-mlir-build -j2
/tmp/mesh-paper-mlir-build/swizzle-opt \
  Mesh-Overlap-Scheduler/mlir/examples/chapter4.mlir --swizzle-cost-model
```

MLIR 是计划属性载体，不直接生成设备指令。Python 和 C 适配器已在当前环境验证；当前环境缺少 MLIR 开发包，C++ pass 的重新构建待具备上述依赖的环境验证。
