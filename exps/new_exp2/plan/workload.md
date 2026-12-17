# 模型支持

MHA: LLaMA2-7B, GPT3-175B
GQA: LLaMA3-8B, LLaMA3.1-405B
MoE: Mixtral-8×7B, DeepSeek-V3

# 不同负载如何评估

结论：**推理时六个模型都只要 1 张 wafer；训练时最少 1 / 1 / 2 / 4 / 1 / 6 张**（依次为 L2-7B、L3-8B、GPT3-175B、L3.1-405B、Mixtral、DeepSeek-V3）。

假设：

- 每张 wafer 有 6×6 die × 64 GB = 2304 GB，只算 90% 可用，剩下 10% 留给通信 buffer 和碎片。
- 训练用混合精度 Adam，每个参数 16 B。activation 按每层每个 micro-batch 34·s·h 字节算（selective recompute）；full recompute 时为 2·s·h。MoE 的 activation 额外乘 1.2 到 1.5。
- 跨 wafer 只做 PP，PP 度 = wafer 数；DP=1，所以是最少 wafer 数。在 1F1B 下，第一个 stage 存 p 个 micro-batch 的 activation，每个 micro-batch 是一条序列。embedding 和 LM head 算在首尾 stage 里。
- 推理用 bf16 权重，KV cache 也是 bf16。

## 训练

| 模型 | 训练状态总量 | 最少 wafer | 最满一张 wafer 的 HBM 占用（s=4K，selective / full） | s=8K selective |
|---|---|---|---|---|
| LLaMA2-7B | 0.11 TB | **1** | 5% | 6% |
| LLaMA3-8B | 0.13 TB | **1** | 6% | 7% |
| Mixtral-8×7B | 0.75 TB | **1** | 34% / 32% | 35% |
| GPT3-175B | 2.80 TB | **2** | 68% / 61% | 75% |
| LLaMA3.1-405B | 6.48 TB | **4** | 85% / 73% | **97%，需要 full recompute** |
| DeepSeek-V3 | 10.74 TB | **6** | 88% / 85% | 91% |

- **小模型（7B、8B）**：一个 2×2 submesh（256 GB）就放得下一个副本。所以一张 wafer 上同时跑多个 DP 副本，submesh 的大小取决于吞吐，而不是容量。
- **405B**：3 张 wafer 时光训练状态就占每张约 94%，所以至少要 4 张。s=8K 时必须开 full recompute。旧版把它放在单 wafer 上，差了 3 张以上。
- **DeepSeek-V3**：5 张不够。6 张时占用约 85% 到 88%，比较紧，7 到 8 张会宽松一些。表里按每层参数相同来估，实际上前 3 层是 dense 层，参数轻得多，所以真实的 stage 切分比表中略好。
- **最少不等于实际部署**：真实训练会再加 DP 来提吞吐，跨 wafer 做 ZeRO-1 后每张 wafer 的占用还会降低。实验只需要仿真瓶颈 stage（单张 wafer），再按 T_iter ≈ (m+p−1)·T_stage + 暴露的 DP 同步时间，外推出整个迭代的时间。

## 推理

| 模型 | bf16 权重 | 单实例最少 die 数 | 每 token 的 KV | 整张 wafer 可放的序列数（4K / 32K / 128K） | 建议的实例 submesh |
|---|---|---|---|---|---|
| LLaMA2-7B | 13 GB | 1 | 512 KB（MHA） | 959 / 119 / 29 | 1×1 或 1×2，多个副本 |
| LLaMA3-8B | 16 GB | 1 | 128 KB（GQA） | 3832 / 479 / 119 | 1×1 或 1×2，多个副本 |
| Mixtral | 93 GB | 2 | 128 KB | 3688 / 461 / 115 | 2×2 |
| GPT3-175B | 350 GB | 7 | **4.5 MB**（MHA） | 89 / **11** / 2 | 3×3 或 4×4 |
| LLaMA3.1-405B | 810 GB | 15 | 504 KB | 597 / 74 / 18 | 4×6 或整张 wafer |
| DeepSeek-V3 | 1342 GB（FP8 为 671 GB） | 24（FP8 为 12） | 69 KB（MLA） | 2541 / 317 / 79 | 整张 wafer（FP8 时可放 2 个实例） |

- **prefill 和 decode 的 wafer 数相同**：两者权重一样。prefill 只多出一个 batch 的临时 activation，量很小。真正的差别在于 decode 的 batch 上限受 KV 容量限制。
- **MHA 和 GQA 的对比在这里最明显**：7B 和 8B 的 h 相同，但 8B 能放的序列数是 7B 的 4 倍。GPT3 在 32K 上下文时整张 wafer 只能放 11 条序列，是典型的受 KV 容量限制的例子。405B 虽然大 2.3 倍，能放的序列数反而是 GPT3 的约 7 倍。
- **GPT3 用 3×3 是可行的**：96 个 head 能被 3 整除，用 N×K 的 2D 切分时，每个方向只需要 head 数被 3 整除。但如果按 TP=9 的 1D 切分就不行。
- **DeepSeek-V3 的 EP**：256 个 expert 不能平分到 36 个 die 上。用 32 个 die 时每个 die 放 8 个 expert，剩下 4 个 die 可以放 attention 和 shared expert。这是一个可以单独讨论的部署细节。

## 推理PD分离部署

结论：**主实验用 PD 分离**。模型较小时，prefill 和 decode 在同一张 wafer 上按空间划分 die；DeepSeek-V3 这类放不下两份权重的大模型，分到两张 wafer。PD 融合（chunked prefill）只作为补充实验，不进入主结果。

注意：上面的推理表是按"融合、单份权重"算的。改成分离后，decode 一侧的 KV 容量以下表为准。

**两种方式对比**

| | PD 分离 | PD 融合（continuous batching + chunked prefill） |
|---|---|---|
| GEMM 形状 | prefill：M = b·s，很大；decode：M = b，很小。两类形状界限清楚 | 混合 batch：M = decode 的 token 数 + 一个 prefill chunk，介于两者之间 |
| submesh | 两种阶段各选各的：prefill 追求 TTFT，decode 受 KV 容量和带宽限制 | 只能用一个 submesh，两者折中 |
| 权重 | 两份 | 一份 |
| 额外开销 | KV 从 prefill 实例传到 decode 实例 | prefill 和 decode 互相干扰，TPOT 抖动 |
| 业界做法 | DistServe、Splitwise、Mooncake、DeepSeek-V3 的线上部署、NVIDIA Dynamo | vLLM、Sarathi-Serve 的默认做法 |

**为什么 wafer 上选分离**

1. **KV 传输成本低**：在 GPU 集群上，分离的主要代价是 KV 要走 RDMA 跨节点传；在 wafer 上，同一张 wafer 内走 D2D（每条边每个方向 1 TB/s），代价小很多。这是 wafer 架构本身的优势，可以写进论文。
2. **和实验设计一致**：论文按 training / prefill / decode 三个阶段组织负载。分离后，每个阶段对应自己的 submesh，"每个模型、每个阶段有一个 GEMM–submesh 对"的说法才能直接成立。融合会把两个阶段的形状混在一起，削弱"不同配对选出不同 Σ"这个结论。
3. **公平且容易复现**：每个阶段的指标单独报告（prefill 报 TTFT，decode 报 TPOT 约束下的吞吐），baseline 和 WiGHT 在同一种部署方式下比较，不会混入调度器的干扰效应。

**每个模型怎么放**（单张 wafer 按 90% 计，约 2074 GB）

| 模型 | prefill 实例 | decode 实例 | 放法 |
|---|---|---|---|
| LLaMA2-7B / LLaMA3-8B | 1×2 或 2×2，多个副本 | 1×1 或 1×2，多个副本 | 同一张 wafer，按 P:D 比例分配 die |
| Mixtral | 2×2 | 2×2 或 2×4 | 同一张 wafer |
| GPT3-175B | 3×3（576 GB） | 4×6（1536 GB，KV 约 1 TB，4K 上下文时约 55 条序列） | 同一张 wafer，共 33 个 die |
| LLaMA3.1-405B | 4×4（1 TB，剩约 110 GB 给 in-flight 的 KV） | 剩下的 20 个 die（权重之外约 340 GB 给 KV，4K 上下文时约 166 条序列） | 同一张 wafer 勉强可行。decode 容量从融合时的约 597 条降到约 166 条。更合理的是跨 2 张 wafer |
| DeepSeek-V3 | 整张 wafer | 整张 wafer | bf16 两份权重共 2.7 TB，一张放不下，所以 **prefill 一张、decode 一张**。MLA 的 KV 很小（4K 上下文时每个请求约 0.28 GB），跨 wafer 传输压力小。另一种做法是按 DeepSeek 自己的方案用 FP8，两份 671 GB 的权重可以放进一张 wafer，但硬件需要支持 FP8 |

**需要处理的三个问题**

1. **KV 传输量不能忽略，而且 MHA 和 GQA 差别很大**。4K 上下文时，每个请求的 KV：GPT3（MHA）18.9 GB，405B 2 GB，DeepSeek-V3（MLA）0.28 GB。可以按层流式传输，在 prefill 计算下一层时传上一层的 KV，把传输和计算重叠起来。这也是"通信隐藏在计算后面"的一种形式，但它不是 GEMM 级的，论文中最多作为讨论，不计入 WiGHT 的收益。
2. **P:D 的 die 比例**：给定一个请求分布（例如输入 2K、输出 512 token，或者用公开的 trace），按 DistServe 的 goodput 方法选比例，使 prefill 的产出速率匹配 decode 的消耗速率。这个比例作为外层变量，baseline 和 WiGHT 各自用自己的代价模型选比例。如果不想引入这层复杂度，主实验可以只报单个实例的指标（TTFT、TPOT、每个 die 的吞吐），整张 wafer 的 goodput 作为补充。
3. **融合作为补充实验**：chunked prefill 下 GEMM 的 M 介于 prefill 和 decode 之间。可以把它放进实验 1B 的 M 扫描，说明 WiGHT 在中间形状上的表现，不必单独做端到端实验。

**对实验的影响**

- 每个推理负载拆成 **prefill 实例** 和 **decode 实例**，各自走一遍"找最优切分"，各自得到 GEMM–submesh 对。这样每个模型的两个推理阶段在 submesh 上通常不同，正好能体现"配对随阶段变化"。
- 端到端推理报告两种结果：
  - 单个实例：TTFT，以及 TPOT 约束下每个 die 的吞吐。
  - 整张 wafer：在给定请求分布下，PD 分离部署的 goodput。



## 实验设置影响

- **训练**：每个模型都在可行的 wafer 数上运行（1/1/2/4/1/6），只仿真瓶颈 stage 所在的那张 wafer。405B 和 DeepSeek-V3 不再需要列为"理想化研究"，这样就修正了旧版把放不下的配置算进 geomean 的问题。
- **推理**：都是单张 wafer，按上表的实例 submesh 运行。小模型用"单实例吞吐 × 副本数"换算成整张 wafer 的吞吐。

