# Exp1 operator overlap experiment

This experiment uses the exp1-1 dense and exp1-2 MoE workloads. The main
configuration has 1024 TFLOP/s theoretical tensor compute per die. HBM service
is excluded from every performance comparison; HBM capacity and service
estimates remain audit fields.

## Reproduce

From `/workspace`:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 exps/new_exp1/operator_overlap/run_experiment.py
PYTHONDONTWRITEBYTECODE=1 python3 exps/new_exp1/operator_overlap/plot_results.py
```

The run writes 192 records to `results/results.csv` and `results/results.json`,
a summary to `results/summary.json`, eight dense SVGs and two MoE SVGs.
To rerun only the MoE family and redraw only its two figures:

```bash
python3 exps/new_exp1/operator_overlap/run_experiment.py --family exp1_2 --output exps/new_exp1/operator_overlap/results/exp1_2/h1024
python3 exps/new_exp1/operator_overlap/plot_results.py --input exps/new_exp1/operator_overlap/results/exp1_2/h1024/results.csv
```

## Dense workloads: shapes, not prescribed collectives

Exp1-1 names its two workloads `GEMM_FIRST` and `GEMM_SECOND`: the first and
second GEMM shapes in each attention/MLP case. It preserves the existing
logical shape table: attention uses `(S, QKV, H)` and `(S, H, QKV)`; MLP uses
`(S, I, H)` and `(S, H, I)`, in `(M, N, K)` order. In particular, the existing
attention second-GEMM QKV-width convention is retained; this change does not
reinterpret it as a standard O-projection shape.

Neither position fixes the compute partition or collective. Both search all
12 dense `paper_scheduler` partitions. `streams()` derives the input/output
communications from the selected Sigma and actual tensor shapes: 1D m/n
compute partitions induce an operand AG, a k partition induces RS or AR,
and 2D partitions can induce AG+AG, AG+RS, or AG+AR (with axis-dependent order).
The grid+epsilon reference derives its own streams from the same selected
Sigma and its fixed XY orientation. The serial reference uses the optimized
structure's streams. No AG/RS constraint is inferred from a workload name.

Results include `layer`, `gemm_position`, `logical_shape`, each schedule's
local shape, collective names, communication volume, and full stream metadata
(tensor, direction, axis, rank count, and bytes). Dense figures are now named
`<mesh>_gemm_first_dual_axis.svg` and `<mesh>_gemm_second_dual_axis.svg`.
They display the chosen collectives below each case and stream details in SVG
bar tooltips. Plotting retires the corresponding old `ag_gemm`/`gemm_rs` files.

## Search and the three compared times

`paper_scheduler.optimize` first searches Sigma, Phi, mechanism and numerical
granularity using its partition, overlap-structure and parameter pruning. The
experiment collects feasible witnesses from that search and retains the top
8 by mesh time plus the best for each partition and overlap family. It replays
16-core placed, 12+4 static and phase-switch core mappings for each retained
candidate and chooses the lowest combined mesh/intra-die time. The original
mesh optimum and the reranked choice are both recorded. The three-stage mesh
search is certified for its own objective; the shortlist rerank is **not** a
certified global optimum under the combined resource model.

All comparisons use the selected Sigma. The figure has one optimized bar and
two baseline markers:

- **Serial phases / no overlap:** use the selected core mapping and local
  dataflow. Replay GEMM plus necessary local operand transport without D2D;
  replay the D2D collective separately without GEMM; add the two durations.
  D2D-only time includes its physical-link floor and its standalone on-chip
  DTE/NoC service. Neither phase suffers compute-versus-D2D contention.
- **Fixed grid + epsilon:** same selected Sigma, exactly 128 slices per stream,
  two buffers, and the first legal slice dimension in deterministic m/n/k
  order. Slice count is never latency-optimized. All 16 cores share local and
  D2D transfer resources; a declared 150 ns intra-die barrier is paid for
  each epsilon slice. Dense local traffic is recomputed from this reference's
  actual local GEMM shape using the same m/n template rule as optimization;
  no old AG/RS trace volume is inherited.

The previous `C+M` reference remains in `ideal_no_overlap_s` and
`ideal_no_overlap_tflops` as a theoretical lower-bound audit. Its `C` is
padded GEMM FLOPs divided by die count times 1024 TFLOP/s, and `M` is an ideal
physical D2D link floor. It excludes mandatory local movement and D2D
endpoint service, so it is not used as the no-overlap point in the figures.
The green line is now the ideal-overlap bottleneck time divided by optimized
time: `max(isolated_compute_with_local_transport,
isolated_collective_with_DTE_NoC) / optimized_s`. Both isolated times are
the two phases of the displayed no-overlap baseline. Equivalently, it is
actual overlap speedup divided by the ideal overlap speedup ceiling for
those same phases. The pure logical compute ratio remains in `compute_fraction`
as an audit field.

## Intra-die model

A fluid replay represents 16 cores as a directed 4x4 mesh. Transfers follow
XY routes and share each 256 GB/s NoC link, 256 GB/s per-core DTE, and an
assumed 1 TB/s per-core SRAM port by max-min fair sharing. Each compute job
uses its PE at `die_flops/16` and SRAM with a declared 72 FLOP/byte tile
intensity. The PE rate follows the configured die rate; it is not fixed at
64 TFLOP/s for sensitivity runs.

Dense GEMM uses Section 5.2 m/n core dataflow templates evaluated on each
candidate's `local_shape`. A `pm x pn` core layout moves
`2*m*k*(pn-1) + 2*k*n*(pm-1)` operand bytes; the minimum-volume legal core
factorization is selected. A dedicated communication core group adds one
`2*m*n` output transfer. Fixed-grid uses 16 shared cores; optimized candidates
also consider dedicated core groups. Phase switching redistributes one
conservative double-buffered tile live set per core, bounded by the current
local dimensions. MoE now uses the same shape-derived m/n template for the optimized
schedule and the grid+epsilon reference (exp1-2's recorded local volumes are
no longer used); only the phase-switch live set is still taken from exp1-2.

Dense dimensions start directly from the logical GEMM shape, with the uniform
`lcm(128, die_count)` alignment needed by the fixed-slice comparison. Old
operator-specific TP padding, local trace traffic, and FLOP-ratio traffic
scaling are not used. The HBM audit counts initial tensor shards under the
selected Sigma, including AR output replication; it is excluded from all
three compared execution times.

`results.csv` also reports `padding_efficiency`, the old pure-compute ratio,
and a separate resource lower bound from the largest padded-compute, D2D,
NoC-link, DTE-endpoint or SRAM-port demand. Its
`resource_floor_fraction = resource_floor_s / optimized_s` is a resource
diagnostic, separate from the requested ideal-overlap line. The resource
bound can be tighter when compute and communication share a DTE or SRAM port.
Small-sequence cases can remain lower because their independently measured
phases share the same DTE endpoint capacity when executed concurrently.

MoE placement is routed explicitly on the 6x6 wafer. Each reported compact
or noncompact point includes all nine simultaneously active EP groups, using
the exp1-2 balanced assignment matrix and expert-to-rank ownership. Each
remote A2A flow follows an X-first route; Combine reverses Dispatch's flow
direction. Directed-link bytes are summed across groups before computing the
maximum link-service time. The maximum per-die injection/ejection load also
constrains communication. The physical route floor and maximum hop count
enter the scheduler's personalized A2A coefficients; B0 additionally pays
the physical per-hop latency in its standalone communication phase.
`results.csv` records the full directed-link load map, critical link, maximum
hops, link bytes, injection/ejection bytes, and transit bytes per physical die.
For each routed flow, every intermediate die receives its two adjacent route
edges as an ingress/egress port pair. Four parallel border-core lanes carry
that pair across the die's 4x4 NoC. These flows compete with local traffic
in the existing max-min fair replay; the slowest of all 36 active dies sets
the on-chip time. The model assumes router forwarding without writing transit
data to core SRAM or consuming an endpoint DMA/DTE channel. This is an
explicit architecture assumption, not a measured property of the target.
Dispatch and Combine use the same balanced assignment counts with all A2A
routes reversed. Equal A2A payloads therefore give reversed directed-link
load maps, while B0 can differ because their GEMM and local transport costs
are different. The scheduler's MoE fallback A2A payload uses Dispatch's input
hidden dimension `K` and Combine's output hidden dimension `N`; both now
produce equal payloads for the paired cases. Longer routes do not multiply
the full message service time;
their resource cost can still be hidden behind compute or other on-chip work.
In the H1024 rerun, DeepSeek long-sequence Dispatch's busiest modeled on-chip
NoC resource increases from 190 to 454 MB under noncompact placement, but
its 256 GB/s service floor remains below the 4.386 ms compute-dominated
optimized time. Thus the optimized bars differ by only the 8 ns change in
route-hop tail; the model does not claim a 1–3% slowdown. Reproducing such a
slowdown would require measured router/port behavior or a per-slice packet
arrival and backpressure replay. Mixtral's short-sequence Dispatch and Combine
now each add 6.728 µs to the B0 A2A phase when moved to noncompact placement.

This is an analytical resource projection, not Section 5's full graph search
or cycle-accurate SystemC simulation. The local routing uses generic paths
for each template's aggregate bytes, not an exact tiled SUMMA multicast trace.
The dataflow formula assumes tiles remain resident for their reuse window;
per-core live sets are not independently proved to fit beyond the scheduler's
aggregate 48 MiB SRAM check. NoC, DTE, SRAM and barrier coefficients have not
been calibrated to the target hardware. The MoE D2D model replays physical
routes and aggregate link loads but does not cycle-simulate packet arrivals
or per-slice backpressure.
