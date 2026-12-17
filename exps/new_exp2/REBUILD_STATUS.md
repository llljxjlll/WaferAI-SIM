# TP>=2 rebuild complete

User-required TP=1 prohibition fully applied and all experiments rerun under H1024.

- 36 deployment cases, 72 independently optimized base/W configs, 24 main E2E comparisons and 4 SVGs regenerated.
- Every parent/dense TP, every expert TP and every exported physical GEMM group has at least 2 dies. Final independent scan found actual minima 2/2/2.
- 76 scheduler + 8 exp1 compatibility + 13 E2E tests passed (97 total), including full physical-TP checks across all 72 configs.
- All 72 training micro candidates freshly computed for input digest ef916ee89367a052c534; 65 feasible. No older experimental caches or optima reused.
- Two completed worker results were recovered from verified current-run caches after an execution/log-lock blockage. Execution helper uses spawn; exact equivalence preflight passed. Original/new orchestration code hashes, 72 cache checksums and original source snapshot recorded in executor_recovery.json. Scientific model sources and input digest unchanged throughout recovery.
- Model/input/config/plot/cache/orchestration hashes and SVG XML verified after completion. No simulator invoked.

Current deployment: res_resource_h1024_tp2/
Report: exp2/reports/experiment_report.md
Summary: exp2/results/summary.csv
Constraint config: configs/experiment_tp2.json
Reproduce: python3 exps/new_exp2/run_tp2_rebuild.py
Previous allowed-TP1 data retained in res_resource_h1024/ and exp2/*_tp1_allowed/.

Small-model training GEMM/system speedups:
LLaMA2 SS 1.129145/1.074201; LS 1.088311/1.039152.
LLaMA3 SS 1.105869/1.052361; LS 1.820942/1.041084.
Training system range 1.023287–1.176760; PD range 1.000000–1.007272.
