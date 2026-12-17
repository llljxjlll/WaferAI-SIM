# H1024 最优部署阵列

以下为 W 的独立最优配置；每格依次为 SS / LS。完整 base/W 比较见 [optimal_configs.csv](optimal_configs.csv)。

| 模型 | 训练 | Prefill | Decode |
|---|---|---|---|
| llama2_7b | 1x1 / 1x1 | 1x4 / 1x1 | 1x6 / 5x5 |
| llama3_8b | 1x1 / 1x1 | 1x4 / 4x2 | 5x3 / 6x4 |
| gpt3_175b | 3x3 / 3x3 | 6x1 / 6x2 | 6x5 / 6x4 |
| llama3_1_405b | 6x3 / 3x3 | 4x4 / 4x4 | 6x6 / 6x6 |
| mixtral_8x7b | 1x1 / 2x1 | 1x6 / 4x2 | 5x6 / 6x4 |
| deepseek_v3 | 2x2 / 3x3 | 4x6 / 4x6 | 6x6 / 6x6 |

父阵列与 expert TP 不同。训练 batch 为 global batch；推理 batch 为每实例 batch。

| 模型 | 长度 | 阶段 | 父阵列 | EP/expert TP | batch | micro | DP/PP | P/D 副本 | 配置 |
|---|---|---|---|---|---:|---:|---|---|---|
| deepseek_v3 | LS | prefill | 4x6 | [[8, 3]] | 1 | 1 | 1/1 | 1/1 | [W](deepseek_v3/prefill_LS_s32768/config_W_star.json) |
| deepseek_v3 | LS | decode | 6x6 | [[4, 9]] | 4 | 1 | 1/1 | 1/1 | [W](deepseek_v3/decode_LS_s32768/config_W_star.json) |
| deepseek_v3 | LS | training | 3x3 | [[1, 9]] | 1024 | 2 | 4/6 | — | [W](deepseek_v3/training_LS_s32768/config_W_star.json) |
| deepseek_v3 | SS | prefill | 4x6 | [[8, 3]] | 1 | 1 | 1/1 | 1/1 | [W](deepseek_v3/prefill_SS_s2048/config_W_star.json) |
| deepseek_v3 | SS | decode | 6x6 | [[4, 9]] | 16 | 1 | 1/1 | 1/1 | [W](deepseek_v3/decode_SS_s2048/config_W_star.json) |
| deepseek_v3 | SS | training | 2x2 | [[4, 1]] | 1024 | 8 | 8/6 | — | [W](deepseek_v3/training_SS_s2048/config_W_star.json) |
| gpt3_175b | LS | prefill | 6x2 | — | 1 | 1 | 1/1 | 1/1 | [W](gpt3_175b/prefill_LS_s32768/config_W_star.json) |
| gpt3_175b | LS | decode | 6x4 | — | 2 | 1 | 1/1 | 1/1 | [W](gpt3_175b/decode_LS_s32768/config_W_star.json) |
| gpt3_175b | LS | training | 3x3 | — | 1024 | 2 | 4/2 | — | [W](gpt3_175b/training_LS_s32768/config_W_star.json) |
| gpt3_175b | SS | prefill | 6x1 | — | 1 | 1 | 1/1 | 1/1 | [W](gpt3_175b/prefill_SS_s2048/config_W_star.json) |
| gpt3_175b | SS | decode | 6x5 | — | 32 | 1 | 1/1 | 1/1 | [W](gpt3_175b/decode_SS_s2048/config_W_star.json) |
| gpt3_175b | SS | training | 3x3 | — | 1024 | 8 | 4/2 | — | [W](gpt3_175b/training_SS_s2048/config_W_star.json) |
| llama2_7b | LS | prefill | 1x1 | — | 2 | 1 | 1/1 | 6/1 | [W](llama2_7b/prefill_LS_s32768/config_W_star.json) |
| llama2_7b | LS | decode | 5x5 | — | 32 | 1 | 1/1 | 6/1 | [W](llama2_7b/decode_LS_s32768/config_W_star.json) |
| llama2_7b | LS | training | 1x1 | — | 1024 | 4 | 32/1 | — | [W](llama2_7b/training_LS_s32768/config_W_star.json) |
| llama2_7b | SS | prefill | 1x4 | — | 1 | 1 | 1/1 | 1/5 | [W](llama2_7b/prefill_SS_s2048/config_W_star.json) |
| llama2_7b | SS | decode | 1x6 | — | 128 | 1 | 1/1 | 1/5 | [W](llama2_7b/decode_SS_s2048/config_W_star.json) |
| llama2_7b | SS | training | 1x1 | — | 1024 | 4 | 32/1 | — | [W](llama2_7b/training_SS_s2048/config_W_star.json) |
| llama3_1_405b | LS | prefill | 4x4 | — | 1 | 1 | 1/1 | 1/1 | [W](llama3_1_405b/prefill_LS_s32768/config_W_star.json) |
| llama3_1_405b | LS | decode | 6x6 | — | 1 | 1 | 1/1 | 1/1 | [W](llama3_1_405b/decode_LS_s32768/config_W_star.json) |
| llama3_1_405b | LS | training | 3x3 | — | 1024 | 1 | 4/4 | — | [W](llama3_1_405b/training_LS_s32768/config_W_star.json) |
| llama3_1_405b | SS | prefill | 4x4 | — | 1 | 1 | 1/1 | 1/1 | [W](llama3_1_405b/prefill_SS_s2048/config_W_star.json) |
| llama3_1_405b | SS | decode | 6x6 | — | 16 | 1 | 1/1 | 1/1 | [W](llama3_1_405b/decode_SS_s2048/config_W_star.json) |
| llama3_1_405b | SS | training | 6x3 | — | 1024 | 2 | 2/4 | — | [W](llama3_1_405b/training_SS_s2048/config_W_star.json) |
| llama3_8b | LS | prefill | 4x2 | — | 1 | 1 | 1/1 | 1/1 | [W](llama3_8b/prefill_LS_s32768/config_W_star.json) |
| llama3_8b | LS | decode | 6x4 | — | 32 | 1 | 1/1 | 1/1 | [W](llama3_8b/decode_LS_s32768/config_W_star.json) |
| llama3_8b | LS | training | 1x1 | — | 1024 | 4 | 32/1 | — | [W](llama3_8b/training_LS_s32768/config_W_star.json) |
| llama3_8b | SS | prefill | 1x4 | — | 1 | 1 | 1/1 | 1/2 | [W](llama3_8b/prefill_SS_s2048/config_W_star.json) |
| llama3_8b | SS | decode | 5x3 | — | 256 | 1 | 1/1 | 1/2 | [W](llama3_8b/decode_SS_s2048/config_W_star.json) |
| llama3_8b | SS | training | 1x1 | — | 1024 | 4 | 32/1 | — | [W](llama3_8b/training_SS_s2048/config_W_star.json) |
| mixtral_8x7b | LS | prefill | 4x2 | [[8, 1]] | 2 | 1 | 1/1 | 1/1 | [W](mixtral_8x7b/prefill_LS_s32768/config_W_star.json) |
| mixtral_8x7b | LS | decode | 6x4 | [[8, 3]] | 32 | 1 | 1/1 | 1/1 | [W](mixtral_8x7b/decode_LS_s32768/config_W_star.json) |
| mixtral_8x7b | LS | training | 2x1 | [[2, 1]] | 1024 | 4 | 16/1 | — | [W](mixtral_8x7b/training_LS_s32768/config_W_star.json) |
| mixtral_8x7b | SS | prefill | 1x6 | [[2, 3]] | 4 | 1 | 1/1 | 1/1 | [W](mixtral_8x7b/prefill_SS_s2048/config_W_star.json) |
| mixtral_8x7b | SS | decode | 5x6 | [[2, 15]] | 512 | 1 | 1/1 | 1/1 | [W](mixtral_8x7b/decode_SS_s2048/config_W_star.json) |
| mixtral_8x7b | SS | training | 1x1 | [[1, 1]] | 1024 | 32 | 32/1 | — | [W](mixtral_8x7b/training_SS_s2048/config_W_star.json) |

最优性限定于当前候选、batch 菜单、布局状态和物理摆放域；聚合资源重放未经硬件校准，没有运行仿真器。
