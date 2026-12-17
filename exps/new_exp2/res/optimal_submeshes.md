# 最优 submesh 汇总

以下为 config_W* 的父实例阵列。每格顺序为 **SS / LS**（输入 2048 / 32768）；维度均为物理 die 阵列，不是 core 阵列。

| 模型 | 训练 | Prefill | Decode |
|---|---|---|---|
| LLaMA2-7B | 3×3 / 3×3 | 1×1 / 2×4 | 1×2 / 6×2 |
| LLaMA3-8B | 3×3 / 3×3 | 3×5 / 2×4 | 1×2 / 5×2 |
| GPT3-175B | 6×3 / 6×3 | 3×3 / 4×6 | 3×5 / 2×6 |
| LLaMA3.1-405B | 6×6 / 6×6 | 6×3 / 6×6 | 4×6 / 4×4 |
| Mixtral-8×7B | 3×3 / 3×3 | 1×2 / 1×4 | 3×6 / 5×2 |
| DeepSeek-V3 | 6×6 / 6×3 | 4×6 / 6×6 | 6×6 / 5×5 |

父阵列大小不等于 MoE expert TP 组大小。下表列出 EP 与 expert TP；EP=1 表示没有跨 die 的 EP A2A。真实跨 hop 路径在各场景 topologies.json。

| 模型 | 长度 | 阶段 | 父阵列 | EP / expert TP | Batch | Micro-batch | DP / PP | P / D 副本 | 配置 |
|---|---|---|---|---|---:|---:|---|---|---|
| llama2_7b | SS | training | 3x3 | — | 1024 | 32 | 4 / 1 | — | [W](llama2_7b/training_SS_s2048/config_W_star.json) |
| llama2_7b | SS | prefill | 1x1 | — | 1 | 1 | 1 / 1 | 18 / 9 | [W](llama2_7b/prefill_SS_s2048/config_W_star.json) |
| llama2_7b | SS | decode | 1x2 | — | 64 | 1 | 1 / 1 | 18 / 9 | [W](llama2_7b/decode_SS_s2048/config_W_star.json) |
| llama2_7b | LS | training | 3x3 | — | 1024 | 2 | 4 / 1 | — | [W](llama2_7b/training_LS_s32768/config_W_star.json) |
| llama2_7b | LS | prefill | 2x4 | — | 8 | 1 | 1 / 1 | 3 / 1 | [W](llama2_7b/prefill_LS_s32768/config_W_star.json) |
| llama2_7b | LS | decode | 6x2 | — | 4 | 1 | 1 / 1 | 3 / 1 | [W](llama2_7b/decode_LS_s32768/config_W_star.json) |
| llama3_8b | SS | training | 3x3 | — | 1024 | 32 | 4 / 1 | — | [W](llama3_8b/training_SS_s2048/config_W_star.json) |
| llama3_8b | SS | prefill | 3x5 | — | 1 | 1 | 1 / 1 | 1 / 9 | [W](llama3_8b/prefill_SS_s2048/config_W_star.json) |
| llama3_8b | SS | decode | 1x2 | — | 64 | 1 | 1 / 1 | 1 / 9 | [W](llama3_8b/decode_SS_s2048/config_W_star.json) |
| llama3_8b | LS | training | 3x3 | — | 1024 | 2 | 4 / 1 | — | [W](llama3_8b/training_LS_s32768/config_W_star.json) |
| llama3_8b | LS | prefill | 2x4 | — | 8 | 1 | 1 / 1 | 3 / 1 | [W](llama3_8b/prefill_LS_s32768/config_W_star.json) |
| llama3_8b | LS | decode | 5x2 | — | 32 | 1 | 1 / 1 | 3 / 1 | [W](llama3_8b/decode_LS_s32768/config_W_star.json) |
| gpt3_175b | SS | training | 6x3 | — | 1024 | 1 | 2 / 2 | — | [W](gpt3_175b/training_SS_s2048/config_W_star.json) |
| gpt3_175b | SS | prefill | 3x3 | — | 2 | 1 | 1 / 1 | 2 / 1 | [W](gpt3_175b/prefill_SS_s2048/config_W_star.json) |
| gpt3_175b | SS | decode | 3x5 | — | 32 | 1 | 1 / 1 | 2 / 1 | [W](gpt3_175b/decode_SS_s2048/config_W_star.json) |
| gpt3_175b | LS | training | 6x3 | — | 1024 | 1 | 2 / 2 | — | [W](gpt3_175b/training_LS_s32768/config_W_star.json) |
| gpt3_175b | LS | prefill | 4x6 | — | 2 | 1 | 1 / 1 | 1 / 1 | [W](gpt3_175b/prefill_LS_s32768/config_W_star.json) |
| gpt3_175b | LS | decode | 2x6 | — | 2 | 1 | 1 / 1 | 1 / 1 | [W](gpt3_175b/decode_LS_s32768/config_W_star.json) |
| llama3_1_405b | SS | training | 6x6 | — | 1024 | 1 | 1 / 4 | — | [W](llama3_1_405b/training_SS_s2048/config_W_star.json) |
| llama3_1_405b | SS | prefill | 6x3 | — | 2 | 1 | 1 / 1 | 2 / 1 | [W](llama3_1_405b/prefill_SS_s2048/config_W_star.json) |
| llama3_1_405b | SS | decode | 4x6 | — | 64 | 1 | 1 / 1 | 2 / 1 | [W](llama3_1_405b/decode_SS_s2048/config_W_star.json) |
| llama3_1_405b | LS | training | 6x6 | — | 1024 | 1 | 1 / 4 | — | [W](llama3_1_405b/training_LS_s32768/config_W_star.json) |
| llama3_1_405b | LS | prefill | 6x6 | — | 2 | 1 | 1 / 1 | 1 / 1 | [W](llama3_1_405b/prefill_LS_s32768/config_W_star.json) |
| llama3_1_405b | LS | decode | 4x4 | — | 4 | 1 | 1 / 1 | 1 / 1 | [W](llama3_1_405b/decode_LS_s32768/config_W_star.json) |
| mixtral_8x7b | SS | training | 3x3 | 1 / 9 | 1024 | 16 | 4 / 1 | — | [W](mixtral_8x7b/training_SS_s2048/config_W_star.json) |
| mixtral_8x7b | SS | prefill | 1x2 | 1 / 2 | 8 | 1 | 1 / 1 | 9 / 1 | [W](mixtral_8x7b/prefill_SS_s2048/config_W_star.json) |
| mixtral_8x7b | SS | decode | 3x6 | 1 / 18 | 256 | 1 | 1 / 1 | 9 / 1 | [W](mixtral_8x7b/decode_SS_s2048/config_W_star.json) |
| mixtral_8x7b | LS | training | 3x3 | 1 / 9 | 1024 | 1 | 4 / 1 | — | [W](mixtral_8x7b/training_LS_s32768/config_W_star.json) |
| mixtral_8x7b | LS | prefill | 1x4 | 1 / 4 | 4 | 1 | 1 / 1 | 6 / 1 | [W](mixtral_8x7b/prefill_LS_s32768/config_W_star.json) |
| mixtral_8x7b | LS | decode | 5x2 | 1 / 10 | 16 | 1 | 1 / 1 | 6 / 1 | [W](mixtral_8x7b/decode_LS_s32768/config_W_star.json) |
| deepseek_v3 | SS | training | 6x6 | 4 / 9 | 1024 | 2 | 1 / 6 | — | [W](deepseek_v3/training_SS_s2048/config_W_star.json) |
| deepseek_v3 | SS | prefill | 4x6 | 8 / 3 | 1 | 1 | 1 / 1 | 1 / 1 | [W](deepseek_v3/prefill_SS_s2048/config_W_star.json) |
| deepseek_v3 | SS | decode | 6x6 | 4 / 9 | 128 | 1 | 1 / 1 | 1 / 1 | [W](deepseek_v3/decode_SS_s2048/config_W_star.json) |
| deepseek_v3 | LS | training | 6x3 | 2 / 9 | 1024 | 2 | 2 / 6 | — | [W](deepseek_v3/training_LS_s32768/config_W_star.json) |
| deepseek_v3 | LS | prefill | 6x6 | 4 / 9 | 8 | 1 | 1 / 1 | 1 / 1 | [W](deepseek_v3/prefill_LS_s32768/config_W_star.json) |
| deepseek_v3 | LS | decode | 5x5 | 1 / 25 | 1 | 1 | 1 / 1 | 1 / 1 | [W](deepseek_v3/decode_LS_s32768/config_W_star.json) |

训练的 Batch 为固定 global batch；推理的 Batch 为每实例 batch，推理副本数独立于模型 DP。推理按 prompt+511 的最坏 decode 上下文估计生成全程容量。

最优性针对明确有限 batch 菜单、矩形摆放域及解析代价模型。联合推理优化的是服务时间约束下的稳态容量代理，未验证排队或 p95/p99 SLO；没有调用仿真器。

完整 base/W 对比见 [optimal_configs.csv](optimal_configs.csv)，参数见 [实验配置](../configs/experiment_realistic.json)。
