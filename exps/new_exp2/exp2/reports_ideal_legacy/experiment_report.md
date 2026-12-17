# 新端到端负载评估结果

采用当前 config_base*/config_W* 的完整负载参数和独立最优部署。每模型 SS/LS 两种条件；训练固定 global batch=1024，推理输出 512 token。

| 模型 | 长度 | 训练 system speedup | 推理 E2E system speedup |
|---|---|---:|---:|
| llama2_7b | SS | 1.0687× | 1.0040× |
| llama2_7b | LS | 1.0479× | 1.0000× |
| llama3_8b | SS | 1.0859× | 1.0000× |
| llama3_8b | LS | 1.0382× | 1.0000× |
| gpt3_175b | SS | 1.0374× | 1.0354× |
| gpt3_175b | LS | 1.0210× | 1.0357× |
| llama3_1_405b | SS | 1.0680× | 1.0662× |
| llama3_1_405b | LS | 1.0426× | 1.0967× |
| mixtral_8x7b | SS | 1.0860× | 1.0093× |
| mixtral_8x7b | LS | 1.0489× | 1.0052× |
| deepseek_v3 | SS | 1.2895× | 1.0683× |
| deepseek_v3 | LS | 1.0665× | 1.1219× |

系统加速比始终为 optimized 吞吐 / baseline 吞吐。训练为完整迭代的有效 tokens/s；推理为包含 P、511 步 D、KV handoff 的 PD 稳态输出 tokens/s。

| 负载 | 模型 | 长度 | baseline | optimized | 单位 | mean GEMM speedup | 同一 W 部署仅重叠均值（辅助） |
|---|---|---|---:|---:|---|---:|---:|
| training | llama2_7b | SS | 93890.877 | 100337.623 | valid_tokens/s | 8.9762× | 1.2064× |
| training | llama2_7b | LS | 40779.986 | 42732.205 | valid_tokens/s | 1.0817× | 1.2064× |
| training | llama3_8b | SS | 85415.977 | 92753.978 | valid_tokens/s | 1.1484× | 1.2046× |
| training | llama3_8b | LS | 39774.560 | 41295.871 | valid_tokens/s | 1.1484× | 1.2046× |
| training | gpt3_175b | SS | 7979.985 | 8278.310 | valid_tokens/s | 1.0313× | 1.1322× |
| training | gpt3_175b | LS | 4482.777 | 4576.916 | valid_tokens/s | 2.0375× | 1.0421× |
| training | llama3_1_405b | SS | 6886.542 | 7354.976 | valid_tokens/s | 2.1597× | 1.2517× |
| training | llama3_1_405b | LS | 4110.254 | 4285.512 | valid_tokens/s | 2.1566× | 1.2497× |
| training | mixtral_8x7b | SS | 52149.511 | 56636.463 | valid_tokens/s | 1.1485× | 1.1721× |
| training | mixtral_8x7b | LS | 30691.398 | 32192.377 | valid_tokens/s | 1.1485× | 1.1721× |
| training | deepseek_v3 | SS | 59412.772 | 76613.060 | valid_tokens/s | 1.4242× | 1.5249× |
| training | deepseek_v3 | LS | 25232.726 | 26910.829 | valid_tokens/s | 1.9683× | 1.3486× |
| inference | llama2_7b | SS | 22018.942 | 22106.748 | generated_tokens/s | 0.6249× | 1.0150× |
| inference | llama2_7b | LS | 1097.763 | 1097.768 | generated_tokens/s | 7.0601× | 1.1678× |
| inference | llama3_8b | SS | 21633.491 | 21633.491 | generated_tokens/s | 2.6318× | 1.2548× |
| inference | llama3_8b | LS | 1066.422 | 1066.441 | generated_tokens/s | 4.6730× | 1.2557× |
| inference | gpt3_175b | SS | 1220.578 | 1263.791 | generated_tokens/s | 1.0367× | 1.0578× |
| inference | gpt3_175b | LS | 68.486 | 70.932 | generated_tokens/s | 1.5542× | 1.0950× |
| inference | llama3_1_405b | SS | 1061.278 | 1131.540 | generated_tokens/s | 1.1742× | 1.2712× |
| inference | llama3_1_405b | LS | 45.964 | 50.408 | generated_tokens/s | 1.5384× | 1.1851× |
| inference | mixtral_8x7b | SS | 17177.419 | 17336.779 | generated_tokens/s | 1.6482× | 1.4437× |
| inference | mixtral_8x7b | LS | 808.952 | 813.172 | generated_tokens/s | 3.3276× | 2.2087× |
| inference | deepseek_v3 | SS | 2788.916 | 2979.452 | generated_tokens/s | 1.4604× | 1.5083× |
| inference | deepseek_v3 | LS | 158.733 | 178.085 | generated_tokens/s | 1.3736× | 1.4908× |

GEMM 主均值来自两套独立最优部署的实际逻辑 GEMM FLOP/s 比，包括 batch、阵列与 Σ 变化；相同工作量时等于时间比。每层节点等权，非 GEMM 和 EP 复合算子不进入均值。辅助列固定 W 部署，仅开关其 GEMM 重叠代价；它与独立最优 base/W 比较有不同含义。

12 个训练、12 个完整推理场景，以及各 12 个 P/D 分项已生成；72 份配置通过 CSV/JSON、容量和预算检查。11 项新测试通过。逐项结果见 [summary.csv](../results/summary.csv)，完整字段见 [README](../README.md)。

主图：[training](../figures/training_e2e.svg)、[inference E2E](../figures/inference_request_e2e.svg)。

全部时间来自部署搜索的解析代价；本轮重算端到端公式，没有运行仿真器或旧资源 DAG。W 为理想重叠估计，推理为服务时间约束下的稳态容量代理，不宣称测得的真实 goodput 或 p95/p99 SLO。
