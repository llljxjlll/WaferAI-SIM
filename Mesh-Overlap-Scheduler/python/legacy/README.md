# 论文对齐前的历史原型

此目录保存对齐前的 V1/V2/V3、旧 V4 和实验生成器，供历史结果追溯。
它们包含 PAPER_ALIGNMENT_REVIEW.md 指出的语义和成本模型问题。
不作为当前 paper/main.pdf 的实现，也不参与当前入口、C/MLIR 搜索或回归测试。

当前入口是上一级 `paper_scheduler.py` / `mesh_overlap.py`。
旧 Python API 不能表达独立 Σcomm、每轴 (d,S,B,b)，已由显式类型接口替代。
