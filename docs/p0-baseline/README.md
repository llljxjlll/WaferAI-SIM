# P0 行为基线

行为提交 `65b0d7fe329560c48cd3d98134b48f9f99f0c1f4`，tree `82b00ae9ec1cf3809e9d37c796630f9b7aa9339f`。公开文档的父提交为 `24d493eab769cdade387f438e5f6e5ad794a9e28`。行为提交从该父提交向前六个提交，源码恢复使用受管私有归档。

本轮交付复用已有记录，业务重跑与重构建均为零。开发及独立构建、ISA 自测、P5 Base 真实仿真均通过。P5 的 4 KiB 情形实际检查了零个保护字节，原独立裁决为 `NEED_EVIDENCE`。B05、B07、B09 的原失败和覆盖缺口均保留。

- [恢复、构建记录与证据索引](reproduction.md)
- [三条主线与 B01–B13 基准清单](benchmarks.md)
- [实验 A/B 对照定义与准入](experiments.md)
