# GEMM–submesh 配对散点图

- [PNG 预览](gemm_submesh_scatter.png)
- [PDF 矢量图](gemm_submesh_scatter.pdf)
- [SVG 矢量图](gemm_submesh_scatter.svg)
- [原始绘图记录](gemm_submesh_scatter_data.csv)
- [合并同坐标后的显示点](gemm_submesh_scatter_points.csv)
- [数据指纹、统计和绘图元数据](gemm_submesh_scatter_metadata.json)

三个子图分别为 training、prefill、decode；颜色对应六个模型。

横轴为有效、未 padding 的 `2*M*N*K`，使用对数坐标。不乘 head/expert 数、调用次数或 micro-batch multiplicity；attention 保留数据中的每 head 矩阵定义。三个子图各自按数据设置横轴范围，纵轴范围相同。

圆点表示 GEMM 实际分配的 TP/计算子组大小，包含 head/query 分配的 attention；原始数据的 `has_TP_collective` 区分其是否真的带 TP collective。三角点仅用于 `expert_*` GEMM 对应且 `EP>1` 的 A2A 通信组，纵轴是实际 EP 组成员数。一个 expert GEMM 可以同时贡献 TP 圆点和 EP 三角点；三角点是其通信上下文，不是多执行了一次 GEMM。`EP=1` 不产生 A2A 点。

例如 DeepSeek 的 EP=4、TP=9 配对：同一 expert GEMM 在 TP 圆点处纵轴为 9，在 EP 三角点处纵轴为 4；不会把 36-die 父阵列误认为 EP 组。

数据以 `../case_mesh_configs.csv` 为完整场景索引，读取 `../all_gemm_submesh_pairs.jsonl` 中的一场景一形状代表，并关联各场景 `topologies.json` 的真实组成员与路径。共有 48 个场景、545 个 GEMM 代表；绘图记录为 545 条 TP 和 28 条 EP A2A。按 `(模型,阶段,组类型,FLOPs,die数)` 合并完全重合的位置后显示 271 个点，不使用 jitter 或坐标偏移。

复现（Python 环境需安装 `Mesh-Overlap-Scheduler/requirements-plot.txt`）：

```bash
python3 Mesh-Overlap-Scheduler/python/plot_gemm_submesh.py \
  --results exps/new_exp1/res \
  --output exps/new_exp1/res/figures
```

添加 `--shared-x` 可让三个子图共用同一横轴范围。本次 Matplotlib 依赖安装在 `/tmp/mesh-pairing-plot-deps`，没有修改搜索器的运行环境；当前环境可用 `PYTHONPATH=/tmp/mesh-pairing-plot-deps` 执行同一命令。绘图不运行搜索或仿真器。
