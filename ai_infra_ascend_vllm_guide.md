# AI Infra 系统学习路线与实战拆解指南（面向华为昇腾 Infra 面试）

> [!NOTE]
> 本文档是一份面向 **AI Infra（特别是华为昇腾生态岗位）** 的端到端系统化学习手册，涵盖：
> 1. **权威学习资料地图**（全球顶配公开资料 + 华为昇腾官方体系 + 你本地仓库已有教程联动）
> 2. **AI Infra 知识全景与昇腾软硬件栈对照**（第一性原理 + NVIDIA vs 昇腾映射）
> 3. **实战案例一：大模型分布式训练逐步拆解**（从单卡 OOM 到 5D 并行 + 流水线演进 + MindSpeed 落地）
> 4. **实战案例二：vLLM 推理引擎技术全景深度拆解**（核心机制 + V1 架构重构 + `vllm-ascend` / CloudMatrix384 适配）
> 5. **4 周面试冲刺路线与昇腾高频连环追问题库**

---

## 一、权威学习资料地图（按优先级精选）

学习 AI Infra 最怕看碎片化二手博客。下面精选的是行业公认的**一手圣经级资料**与**华为昇腾核心技术资料**。

### 1.1 全球 AI Infra 四大基石资料（通用底层能力）

| 资料名称 | 作者 / 来源 | 核心价值 | 推荐阅读方式 |
|---|---|:--|---|
| **《How to Scale Your Model》** ([jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book/)) | Google DeepMind | **全网最硬核的 AI 系统第一性原理教材**。从 Roofline、芯片互连拓扑、集合通信时间公式，一路推到 Transformer 训练与推理的精确计算/显存/通信建模。 | 精读 Part 1–7（Roofline、通信、Sharding、Inference），亲手算里面的例题 |
| **《The Ultra-Scale Playbook》** ([Hugging Face Space](https://huggingface.co/spaces/nanotron/ultrascale-playbook)) | Hugging Face | **大模型 5D 并行工程圣经**。把 DP/ZeRO/FSDP、TP/SP、PP、CP、EP、Kernel Fusion 和计算通信 Overlap 的权衡讲得极其通透，配大量实测数据和可视化图。 | 结合分布式训练章节精读，重点看各种并行组合的显存与通信开销对比 |
| **Stanford CS336: Language Modeling from Scratch** ([stanford-cs336.github.io](https://stanford-cs336.github.io/)) | Stanford | **偏“手写实现”的 LLM 系统课**。要求从零实现 Transformer、Triton FlashAttention、DDP/ZeRO、内存分析与 Scaling Laws。 | 重点看 Systems / Kernels / Parallelism 相关 Lecture 与 Assignment 2 |
| **CMU 10-414 / 714: Deep Learning Systems** ([dlsyscourse.org](https://dlsyscourse.org/)) | 陈天奇 / Zico Kolter | **深度学习框架与编译器底层内功**。从零构建类 PyTorch 框架（Needle），吃透自动微分、计算图、内存布局（Stride）与硬件加速后端。 | 补齐“框架与编译层”短板时选修 |

### 1.2 必读核心系统论文（面试常考原论文细节）

- **训练并行**：Megatron-LM（[1909.08053](https://arxiv.org/abs/1909.08053) TP / [2104.04473](https://arxiv.org/abs/2104.04473) Interleaved PP / [2205.05198](https://arxiv.org/abs/2205.05198) SP）、ZeRO（[1910.02054](https://arxiv.org/abs/1910.02054)）、PyTorch FSDP（[2304.11277](https://arxiv.org/abs/2304.11277)）、Zero-Bubble PP（[2401.10241](https://arxiv.org/abs/2401.10241)）、DeepSeek-V3 技术报告（[2412.19437](https://arxiv.org/abs/2412.19437) — DualPipe / FP8 / MLA / EP 工程细节）。
- **算子与显存**：FlashAttention 1/2/3（Tiling、Online Softmax、SRAM 访存优化）。
- **推理服务**：Orca（OSDI 2022，Continuous Batching 鼻祖）、vLLM / PagedAttention（SOSP 2023，[2309.06180](https://arxiv.org/abs/2309.06180)）、Sarathi-Serve（Chunked Prefill）、DistServe / Splitwise（PD 分离）。

### 1.3 华为昇腾专项权威资料（面试差异化杀手锏）

> [!IMPORTANT]
> 面试华为昇腾 Infra 岗位，**只懂 NVIDIA CUDA/NCCL 是远远不够的**。如果你能清晰说出昇腾的达芬奇分离架构、CANN/Ascend C、HCCL、MindSpeed、MindIE、`vllm-ascend` 以及 CloudMatrix384 超节点的设计思想，面试辨识度会直接拉满。

1. **官方技术文档与开源仓**：
   - **昇腾社区文档中心**（[hiascend.com](https://www.hiascend.com/)）：必看《CANN 架构与基础概念》《Ascend C 算子开发指南》《HCCL 集合通信指南》。
   - **训练加速库**：[`Ascend/MindSpeed`](https://github.com/Ascend/MindSpeed) 与 `Ascend/MindSpeed-LLM`（昇腾生态的 Megatron-LM 适配与深度优化库）。
   - **推理双引擎**：
     - [`vllm-project/vllm-ascend`](https://github.com/vllm-project/vllm-ascend)（vLLM 官方昇腾硬件插件，开源最活跃、代码最好读）。
     - [`Ascend/MindIE-LLM`](https://github.com/Ascend/MindIE-LLM)（华为自研企业级昇腾推理引擎，C++ 调度内核）。
   - **框架适配层**：`Ascend/pytorch`（即 `torch_npu`，理解 PyTorch 如何通过 PrivateUse1 机制对接 NPU）。
2. **两篇必读华为官方前沿系统论文（2025 发布，直接反映昇腾当前最新系统架构）**：
   - ***Serving Large Language Models on Huawei CloudMatrix384***（[arXiv:2506.12708](https://arxiv.org/abs/2506.12708)）：详解 384 颗昇腾 910C + 192 颗鲲鹏 CPU 通过 **Unified Bus (UB)** 组成超节点的架构，以及如何在 CloudMatrix-Infer 上做 **PD 分离**、**缓存池化**与 **大规模专家并行（EP320）** 运行 DeepSeek-R1。
   - ***xDeepServe: Huawei Cloud MaaS on the CloudMatrix384 SuperPod***（[arXiv:2508.02520](https://arxiv.org/abs/2508.02520)）：详解 **Transformerless** 解耦执行架构（Attention 与 MoE 分离部署）以及基于 UB 内存语义的 **XCCL** 微秒级通信库。

### 1.4 联动你当前本地仓库的已有教程

你当前工作区 `ARIS-in-AI-Offer` 里已经沉淀了质量很高的基础理论教程，学习时可以直接互补使用（本地教程侧重公式推导与通用概念，本文档侧重系统工程拆解、vLLM 实现细节与华为昇腾落地）：

- 分布式训练公式与面试题：[distributed_training_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/distributed_training_tutorial.md)
- 推理服务状态机与指标：[llm_inference_serving_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/llm_inference_serving_tutorial.md)
- KV Cache 与投机解码推导：[kv_cache_speculative_decoding_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/kv_cache_speculative_decoding_tutorial.md)
- Attention 与 FlashAttention：[attention_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/attention_tutorial.md)
- MoE 路由与并行：[moe_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/moe_tutorial.md)
- 量化原理与精度权衡：[quantization_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/quantization_tutorial.md)

---

## 二、AI Infra 知识体系全景与华为昇腾核心基础

### 2.1 AI Infra 五层技术栈架构图

```mermaid
flowchart TD
    L5["L5 推理服务与集群调度层<br/>vLLM / SGLang / MindIE / vLLM-Ascend / CloudMatrix-Infer"]
    L4["L4 大规模分布式训练层<br/>Megatron-Core / DeepSpeed / TorchTitan / MindSpeed-LLM"]
    L3["L3 深度学习框架与图执行层<br/>PyTorch + torch.compile / torch_npu / MindSpore / GE"]
    L2["L2 异构计算运行时、算子与通信层<br/>CUDA + Triton + NCCL + CUDA Graph  <-->  CANN + Ascend C + HCCL + ACLGraph"]
    L1["L1 芯片微架构与互联硬件层<br/>GPU SM + TensorCore + NVLink + IB  <-->  Ascend 910B/910C + AIC/AIV + HCCS + RoCE/UB"]

    L5 --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

### 2.2 NVIDIA vs 华为昇腾全栈精确对照表（面试必背）

| 技术层级 | NVIDIA 生态 | 华为昇腾生态 | 关键工程差异（面试官爱问） |
|---|---|---|---|
| **加速芯片** | A100 / H100 / B200 (NVL72) | 昇腾 910B（单 Die）/ 910C（双 Die 合封）/ CloudMatrix384 | GPU 是 SIMT 统一 SM；910B/910C 是 **AIC（Cube）与 AIV（Vector）物理分离（1:2 比例）** |
| **机内高速互联** | NVLink / NVSwitch | **HCCS**（昇腾高速总线）/ **UB（Unified Bus，超节点）** | 节点内带宽远高于跨机；CloudMatrix384 用 UB 将 384 卡拉平为超大 Scale-up 域 |
| **跨机高速网络** | InfiniBand (IB) / RoCEv2 | **RoCEv2**（200G/400G 参数面网络） | RoCE 需重点关注无损以太网配置（PFC/ECN 拥塞控制）与尾延迟 |
| **驱动与异构平台** | CUDA Toolkit / Driver | **CANN**（Compute Architecture for Neural Networks） | CANN 向下管硬件，向上暴露 AscendCL (`aclrt` / `aclnn`) 与图编译器 GE |
| **自定义算子编程** | CUDA C++ / Triton / CUTLASS | **Ascend C** / BiSheng 编译器 / TileLang-Ascend | Ascend C 是显式 DMA 搬运 + **多级软件可控片上缓存（L1/L0A/L0B/L0C/UB）** + **Queue 流水编程** |
| **集合通信库** | NCCL | **HCCL**（及超节点内存语义通信 **XCCL**） | HCCL 针对 HCCS + RoCE 分层拓扑做 Ring / Mesh / Halving-Doubling 路由 |
| **图捕获降开销** | CUDA Graph | **ACLGraph** / GE 静态图下沉 | 昇腾小算子单次下发（Dispatch）开销敏感，极度依赖大算子融合 + 图模式 |
| **PyTorch 适配** | 原生 CUDA 后端 | **`torch_npu`**（基于 PyTorch `PrivateUse1` 扩展） | 注意避免隐式 CPU-NPU 同步（如 `.item()`、动态切片触发 host sync） |
| **分布式训练框架** | Megatron-LM / Core、DeepSpeed | **MindSpeed / MindSpeed-LLM**（Monkey-Patch Megatron）、MindSpore | MindSpeed 以无侵入 Patch 方式适配 Megatron，集成 MC2 通信计算融合算子 |
| **LLM 推理引擎** | vLLM / SGLang / TensorRT-LLM | **`vllm-ascend`**（vLLM 插件）、**MindIE**、xDeepServe | 开放生态靠 `vllm-ascend`，极致软硬协同定制靠 MindIE / CloudMatrix-Infer |

---

### 2.3 三大底层硬核基础（不懂这三条，Infra 优化都是猜盲盒）

#### 基础 1：Roofline 模型与算术强度（Arithmetic Intensity）

任何算子跑在芯片上，耗时都由两个物理上限决定：

$$T_{\text{compute}} = \frac{\text{FLOPs}}{\text{Peak Compute (FLOP/s)}}, \quad T_{\text{memory}} = \frac{\text{Bytes Transferred}}{\text{HBM Bandwidth (Byte/s)}}$$

实际耗时近似满足 $T \ge \max(T_{\text{compute}}, T_{\text{memory}})$。定义**算术强度（AI）**为每搬运 1 字节 HBM 数据能执行的浮点运算次数：

$$\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}}, \qquad \text{硬件拐点 (Ridge Point)} = \frac{\text{Peak Compute}}{\text{HBM Bandwidth}}$$

- **举个直觉例子**：假设某张加速卡 FP16/BF16 算力为 `320 TFLOPS`（$3.2 \times 10^{14}$），HBM 带宽为 `1.6 TB/s`（$1.6 \times 10^{12}$），那么硬件拐点就是：
  $$\text{Ridge Point} = \frac{320 \times 10^{12}}{1.6 \times 10^{12}} = 200\ \text{FLOPs/Byte}$$
- **工程含义**（直接解释 LLM 推理的核心矛盾）：
  - 矩阵乘法 `[B, K] × [K, N]`（FP16，每元素 2 字节）：计算量 $2BKN$，当 $B \ll K, N$ 时主要搬运权重 $2KN$ 字节，因此 $\text{AI} \approx \frac{2BKN}{2KN} = B$！
  - **Decode 阶段（$B=1$ 或很小）**：$\text{AI} \approx B \ll 200$ → **严重 Memory-Bound（显存带宽墙）**！GPU/NPU 95% 的算力都在空等权重和 KV Cache 从 HBM 搬进片上。
  - **Prefill 阶段（一次喂入 $S=2048$ 个 token，等效 $B=2048$）**：$\text{AI} \gg 200$ → **Compute-Bound（算力墙）**！算力被打满。
  - **Element-wise 算子（RMSNorm / SiLU / Softmax / RoPE）**：每读 1 个数只做几次加乘，$\text{AI} \approx 1 \sim 5$ → **极度 Memory-Bound**，因此必须做 **算子融合（Kernel Fusion）**，把中间结果留在片上缓存（SRAM / UB），不写回 HBM！

#### 基础 2：华为昇腾达芬奇分离架构（AIC vs AIV）为什么特别？

```mermaid
flowchart LR
    HBM["HBM 全局显存 (GM)"] <--> L2["L2 Cache (片上共享缓存)"]
    subgraph AIC["AIC (AI Cube 核心, 如 24 核)"]
        L1["L1 Buffer"] --> L0A["L0A / L0B"]
        L0A --> CUBE["3D Cube 矩阵计算单元"]
        CUBE --> L0C["L0C 累加器"]
    end
    subgraph AIV["AIV (AI Vector 核心, 如 48 核, 1:2)"]
        UB["UB (Unified Buffer)"] <--> VEC["Vector SIMD 计算单元"]
    end
    L2 <--> L1
    L0C --> L2
    L2 <--> UB
```

- **核心差异**：NVIDIA GPU 的 Tensor Core（矩阵）和 CUDA Core（向量）在同一个 SM 里共享 Shared Memory / Register File；而昇腾 910B/910C 将 **AIC（专精矩阵乘）** 和 **AIV（专精向量/激活/规约）** 以 **1:2** 的比例物理拆分为独立核心！
- **对写算子（如 FlashAttention）的直接冲击**：
  - Attention 里 `S = Q @ K^T` 在 **AIC** 算，`P = Softmax(S)` 在 **AIV** 算，`O = P @ V` 又回到 **AIC** 算。
  - 两者无法直接通过寄存器传数，必须通过 **L2/GM 中转**，并用 `CrossCoreSetFlag` / `CrossCoreWaitFlag` 做显式核间同步。
  - **极致优化手法（CV 流水线 + Double Buffer）**：当 AIC 在算 Tile `i+1` 的 `Q@K^T` 时，AIV 并行在算 Tile `i` 的 `Softmax`，AIC 同时还在写回或算 Tile `i-1` 的 `P@V`，且数据搬运（MTE2/MTE3）和计算通过 Ping-Pong 双缓冲完全重叠！——面试时讲出这一套，昇腾算子/框架面试官会立刻眼前一亮。

#### 基础 3：集合通信原语与 Ring 算法耗时建模

设 $N$ 张卡，每张卡数据量 $S$ 字节，单向互联带宽为 $B$（如单卡 HCCS 聚合带宽或 RoCE 带宽）：

| 原语 | 语义 | Ring 算法单卡流量 | 通信时间（带宽主导时） | 典型使用场景 |
|---|---|---|---|---|
| **AllReduce** | 所有卡求和，结果每卡一份 | $\frac{2(N-1)}{N} S \approx 2S$ | $\approx \frac{2S}{B}$ | DDP 梯度同步、TP 每层输出聚合 |
| **ReduceScatter** | 求和后按卡均分切片 | $\frac{N-1}{N} S \approx S$ | $\approx \frac{S}{B}$ | ZeRO-2/3 梯度归约、TP+SP 前向/反向切换 |
| **AllGather** | 拼接每卡切片成完整张量 | $\frac{N-1}{N} S \approx S$ | $\approx \frac{S}{B}$ | ZeRO-3/FSDP 参数拉取、TP+SP 汇聚序列 |
| **All-to-All** | 每卡向其他每卡发不同块 | $\frac{N-1}{N} S \approx S$ | $\approx \frac{S}{B}$ | MoE 专家并行（EP）Token Dispatch & Combine |
| **P2P (Send/Recv)** | 点对点发送 | $S$ | $\frac{S}{B}$ | PP 流水线相邻 Stage 传 Activation / 梯度 |

> [!TIP]
> **一条价值百万的恒等式**：$\text{AllReduce} = \text{ReduceScatter} + \text{AllGather}$。它既是 Ring AllReduce 的算法本质，也是 **ZeRO-2/3 拆通信** 和 **Megatron SP（序列并行）** 的全部数学根基！

---

## 三、实战案例一：大规模分布式训练逐步拆解

不要死背并行名词！我们用一个**真实工业场景**从零推演：
> **实战任务**：从头预训练一个 **Llama-3-70B 级别模型**（参数量 $\Phi = 70\text{B}$，层数 $L=80$，隐藏维度 $h=8192$，序列长度 $s=4096$，BF16 混合精度 + AdamW），硬件是 **华为昇腾 Atlas 800T A2（每机 8 张 910B，单卡 64GB HBM，机内 HCCS 互联，机间 RoCE 互联）**。

### Step 1：先算显存账本——为什么单卡绝对装不下？

BF16 混合精度 + AdamW 下，每个参数需要 **16 字节** 静态状态（Model States）：
- BF16 权重：$2\Phi$
- BF16 梯度：$2\Phi$
- FP32 Optimizer States：FP32 Master Weight ($4\Phi$) + 一阶动量 $m$ ($4\Phi$) + 二阶动量 $v$ ($4\Phi$) = $12\Phi$

$$\text{70B 模型静态显存} = 16 \times 70\text{ GB} = \mathbf{1120\text{ GB}}$$

哪怕算上最保守的激活值（Activations，开启 Selective Recompute 后每卡仍需十几 GB）和通信/算子 Workspace，单张 64GB NPU 差了 **20 倍**！怎么切？记住核心原则：**显存沿着“静态状态 + 激活值”切，通信沿着“机内快、机间慢”摆！**

---

### Step 2：数据并行（DDP）→ ZeRO-1/2/3（FSDP）——先切掉静态显存冗余

1. **朴素 DDP**：每张卡存完整的 $1120\text{ GB}$ 静态状态 → **直接 OOM**。反向时用 `AllReduce` 同步梯度，每卡流量 $2\Phi$。
2. **ZeRO 逐级切分**（设数据并行度为 $N_d$）：
   - **ZeRO-1**：切 **Optimizer States**（$12\Phi / N_d$）。单卡显存：$4\Phi + \frac{12\Phi}{N_d}$。通信量仍是 $2\Phi$（几乎零额外开销，**生产环境必开**）。
   - **ZeRO-2**：再切 **Gradients**（$2\Phi / N_d$）。反向用 `ReduceScatter` 同步梯度，优化器更新本地切片后用 `AllGather` 广播更新后的权重。单卡显存：$2\Phi + \frac{14\Phi}{N_d}$，总通信量仍是 **$2\Phi$**（免费午餐！）。
   - **ZeRO-3 / FSDP**：连 **Parameters** 也切掉！单卡静态显存降到 $\frac{16\Phi}{N_d}$。代价是前向算每一层前都要 `AllGather` 拉取该层完整权重（$+\Phi$），反向算梯度前再 `AllGather` 一次（$+\Phi$），算完立即释放，梯度用 `ReduceScatter` 归约（$+\Phi$），总通信量变为 **$3\Phi$**（比 DDP 多 50%）。
3. **工程灵魂：通信计算掩盖（Overlap）**
   - FSDP / ZeRO-3 并不是傻傻等第 $k$ 层权重拉完再算，而是 **Prefetch**：在 NPU/GPU 计算第 $k$ 层的同时，在独立通信流（Stream）里提前 `AllGather` 第 $k+1$ 层的权重！只要每层计算时间 > `AllGather` 时间，这 50% 的额外通信就被彻底隐藏了。
4. **为什么光靠 ZeRO-3 不够？**
   - 当 $N_d$ 很大（例如跨 128 台机器、1024 张卡）时，跨机 RoCE 网络上跑全量 `AllGather` 带宽吃紧，且全局 batch size 有上限（过大会伤害收敛性），单卡还要存单个样本完整的激活值（长序列时仍会 OOM）。所以必须引入 **模型并行（TP + PP）**！

---

### Step 3：机内切宽度——TP（张量并行）+ SP（序列并行）

把单机内的 **8 张卡**组成一个 TP 组（`TP = 8`），全部走超高速机内 **HCCS / NVLink**！

#### 3.1 Megatron-LM 的神来之笔：列切分 → 行切分

看 Transformer 的 MLP 层：$Y = \text{GeLU}(X A) B$。如果按普通想法切矩阵，每层矩阵乘完都要通信一次；但 Megatron 巧妙配对：

1. **第一层线性层 $A$ 按列切分（Column Parallel）**：$A = [A_1, A_2]$，每张卡输入完整 $X$，各自算 $Y_i = \text{GeLU}(X A_i)$。因为 $\text{GeLU}$ 是逐元素操作，$\text{GeLU}([XA_1, XA_2]) = [\text{GeLU}(XA_1), \text{GeLU}(XA_2)]$，**这里完全不需要通信！**
2. **第二层线性层 $B$ 按行切分（Row Parallel）**：$B = \begin{bmatrix} B_1 \\ B_2 \end{bmatrix}$，每张卡算局部乘积 $Z_i = Y_i B_i$，此时 $Z = Z_1 + Z_2$，只需做 **1 次 `AllReduce`** 即可拼出完整输出 $Z$！
3. **Attention 层同理**：按注意力头（Head）切分 $W_Q, W_K, W_V$（列并行），各个头独立算完 Attention 后，$W_O$ 按行切分，最后做 **1 次 `AllReduce`**！

> **算通信账**：每层 Transformer 前向 2 次 `AllReduce`（Attention 后 + MLP 后），反向也是 2 次 `AllReduce`。每次通信量是单卡激活值大小 $2 \cdot b \cdot s \cdot h$ 字节（BF16）。因为每层都要同步、频率极高，**TP 必须锁在单节点内部（TP ≤ 8）**！

#### 3.2 Sequence Parallelism（SP）：零额外通信再砍激活显存

细心看 TP 的遗留问题：LayerNorm、Dropout、残差相加不在矩阵乘里，所以每张 TP 卡都存了**完整重复的输入激活 $X \in \mathbb{R}^{b \times s \times h}$**。

**SP 的改造（利用那条百万恒等式！）**：
- 把 TP 里的 `AllReduce` 拆成两半：
  - Row Parallel 输出后只做 **`ReduceScatter`**（沿序列维度 $s$ 切开，每张卡只拿 $s / \text{TP}$ 长度的序列！）→ 在这 $s/\text{TP}$ 上独立做 Dropout + 残差 + 下一层的 LayerNorm（它们都是逐 Token 独立的，不需要看别的 Token！）。
  - 进入下一个 Column Parallel 前，再做一次 **`AllGather`** 拼回完整序列 $s$。
- **结果**：`ReduceScatter` ($S$) + `AllGather` ($S$) = 原来 `AllReduce` ($2S$)，**总通信量一字节没多**，但把 LayerNorm/Dropout 的激活显存白白砍成原来的 $1/\text{TP}$！而且在昇腾 MindSpeed 中，还支持 **MC2（Matmul + AllGather / ReduceScatter 融合算子）**，把切片通信和矩阵分块计算打成流水线直接重叠！

---

### Step 4：跨机切深度——PP（流水线并行）与气泡消除演进史

假设我们有 64 张卡（8 台 8 卡机），已经用了 `TP = 8`（单机内），现在还剩 8 台机器。70B 模型有 80 层，我们把 **80 层均分到 4 台机器上（`PP = 4`，每台机器一个 Stage，负责 20 层）**，剩下 2 份副本做 `DP = 2`（配 ZeRO-1）。

- **为什么 PP 适合跨机？** 因为相邻 Stage 之间每过 20 层才传一次激活值（P2P `Send/Recv`），数据量小且通信频率比 TP 低 20 倍！
- **核心敌人：流水线气泡（Bubble）与激活显存**。假设一个 Global Batch 切成 $M$ 个 Micro-batch，流水线有 $P$ 个 Stage：

```text
[1] GPipe（先做完所有 F，再做所有 B）：
Stage 0: F0 F1 F2 F3  .  .  .  .  .  . B3 B2 B1 B0
Stage 1:  . F0 F1 F2 F3  .  .  .  . B3 B2 B1 B0  .
Stage 2:  .  . F0 F1 F2 F3  .  . B3 B2 B1 B0  .  .
Stage 3:  .  .  . F0 F1 F2 F3 B3 B2 B1 B0  .  .  .
-> 气泡率 = (P-1)/(M+P-1)；致命伤：Stage 0 必须同时缓存全部 M 个 micro-batch 的激活值！

[2] 1F1B（稳态一前一后）：
Stage 0: F0 F1 F2 F3 B0 F4 B1 F5 B2 ... B4 B5
Stage 1:  . F0 F1 F2 B0 F3 B1 F4 B2 ... B5  .
Stage 2:  .  . F0 F1 B0 F2 B1 F3 B2 ...  .  .
Stage 3:  .  .  . F0 B0 F1 B1 F2 B2 ...  .  .
-> 气泡率不变，但 Stage 0 算完 B0 就释放 F0 激活，峰值激活显存从 O(M) 骤降到 O(P)！
```

- **进阶杀招（面试高频追问）**：
  1. **Interleaved 1F1B（虚拟流水线 VPP）**：每个物理 Stage 不再连续拿 20 层，而是拿 $V$ 个不连续块（如 $V=2$ 时，Stage 0 拿第 1–10 层和第 41–50 层）。气泡率再除以 $V$：$\text{Bubble} \approx \frac{P-1}{V \cdot M}$，代价是跨机 P2P 通信次数变为 $V$ 倍。
  2. **Zero-Bubble PP (ZB-H1 / ZB-V)**：反向传播其实由两步组成——对激活求导 **$B$（Backward for input，上游 Stage 等着它）** 和对权重求导 **$W$（Backward for weight，没人等它，只要 optimizer step 前算完就行！）**。把 $W$ 拆出来专门去填满流水线尾部气泡，理论上可逼近 **0 气泡**！
  3. **DeepSeek-V3 DualPipe（双向流水线，昇腾 MindSpeed 已原生支持）**：从流水线两端同时双向注入 Micro-batch，让一个方向的 Forward 计算与反方向的 Backward 通信（尤其是 MoE 的 `All-to-All`）在同一个时间片里**完美 Overlap**，既把气泡压半，又彻底隐藏了跨机 MoE 通信！

---

### Step 5：面向前沿模型——CP（长上下文并行）与 EP（专家并行）

1. **Context Parallelism (CP / Ring Attention)**：
   - 当训练序列拉到 **128K / 1M** 时，即便开了 SP，Attention 的 KV 和中间状态在单卡依然爆炸。
   - **做法**：把序列沿 $s$ 切成 $C$ 份，每个 CP Rank 持有自己那段 $Q_i, K_i, V_i$。计算 Attention 时，各卡一边用当前的 $K, V$ 算局部 FlashAttention，一边以环形接力（Ring P2P）把 $K, V$ 传给下一张卡，传完一圈用 Online Softmax 汇总结果。计算量是 $O(s^2)$、通信量是 $O(s)$，所以序列越长、通信越容易被完全盖住！（注：Causal Mask 下为防负载不均，会采用 **Zig-Zag 切分**，把首尾短块和长块配对分给同一张卡）。
2. **Expert Parallelism (EP，MoE 大模型核心)**：
   - 如 DeepSeek-V3（671B 总参，256 路由专家，每 token 仅激活 8 个），把不同专家分散放到不同卡上。
   - 前向流：`Router 决定去向` → **`All-to-All` Dispatch**（把 token 发到对应专家所在卡）→ `Grouped GEMM`（本地算专家 FFN）→ **`All-to-All` Combine**（把结果发回原卡）。
   - **三大工程痛点**：
     1. 跨机 `All-to-All` 带宽极其吃紧（需要限制每 token 最多发往的节点数，如 DeepSeek 的 Node-Limited Routing，并用通信计算重叠如 DualPipe）。
     2. 负载不均（热门专家过载，引发全集群等慢卡 Straggler；靠 Auxiliary-Loss-Free 动态偏置平衡）。
     3. 稀疏动态 Shape 导致传统 GEMM 效率低（需要 **Grouped Matmul / GMM** 融合算子）。

---

### Step 6：昇腾 MindSpeed 集群训练的实战诊断与调优清单

面试时问你“给你一个千卡昇腾集群跑 70B/MoE 训练，MFU（Model FLOPs Utilization）只有 25%，你怎么排查和提到 45%+？”——按这 5 步答：

1. **先算理论 MFU**：单步模型有效计算量（Dense 模型经典近似）为 $6 \cdot \Phi \cdot B_{\text{global}} \cdot s$（前向 $2\Phi$，反向 $4\Phi$；开重计算则硬件多算约 $2\Phi$，但分母仍是理论有效计算量 $6\Phi$）：
   $$\text{MFU} = \frac{6 \cdot \Phi \cdot B_{\text{global}} \cdot s}{\text{Step Time} \times N_{\text{NPU}} \times \text{Peak FLOPS}_{\text{NPU}}}$$
2. **拉 Profiling（昇腾 `msprof` / `torch_npu.profiler` + MindStudio Insight）看 Timeline 三大占比**：
   - **Cube/Vector 计算占比低？** 检查是否小算子太多、算子下发（Host Dispatch）出现大量空隙（Gap）→ 开启融合算子（Fused RMSNorm / RoPE / FlashAttention / SwiGLU）、检查 Dataloader/CPU 瓶颈。
   - **Communication（HCCL）暴露时间长、没被盖住？** 检查并行策略是否违背拓扑（如 TP 跨机了！）、检查是否开启 `overlap_grad_reduce` / `overlap_param_gather` / 昇腾 **MC2 融合算子**、检查 RoCE 网卡是否有丢包重传（PFC 死锁/降速）。
   - **Bubble（空闲等待）占比高？** 调大 Micro-batch 数 $M$、开 VPP（Interleaved 1F1B）或 DualPipe；若是 MoE，查是不是某些 Rank 出现严重负载不均或某张慢卡（降频/网络抖动）拖慢全集群（木桶效应）。
3. **显存还剩很多？** 说明你过度切分或过度重计算了！优先关掉全量 Recompute 改成 **Selective Recompute（只重算便宜的 Attention/Norm，保留贵的 GEMM 输出）**，或调大 Micro-batch size 提升算术强度。

---

## 四、实战案例二：vLLM 推理引擎技术全景深度拆解

如果说训练比的是**吞吐（MFU）与稳定性**，那么大模型推理比的就是 **SLO 约束下的 Goodput（吞吐）与延迟（TTFT / TPOT）极限压榨**。vLLM 是当前工业界最具代表性的开源 LLM Serving 引擎，并且已从经典 **V0** 全面演进到重构后的 **V1 架构**，同时通过 **`vllm-ascend`** 深度落地华为昇腾。

### 4.1 宏观全景：vLLM V1 多进程执行架构

> [!NOTE]
> **为什么 vLLM 要从 V0 重构到 V1？**
> V0 时代，调度器、Tokenizer、HTTP 处理和部分模型逻辑耦合严重，随着 Prefix Caching、Chunked Prefill、多模态、投机解码层层打补丁，**Python CPU 调度开销竟然超过了 GPU 执行时间**（尤其小模型/高并发 Decode 时，GPU 频繁空等 CPU）。**V1 彻底推倒重来，做成“零额外开销、极简统一调度、进程彻底隔离”的现代引擎。**

```mermaid
flowchart LR
    Client["客户端请求 (OpenAI API)"] --> API["API Server 进程<br/>HTTP / Tokenize / Detokenize / Stream"]
    API <-->|"ZeroMQ IPC (异步非阻塞)"| EC["EngineCore 进程 (核心大脑)<br/>Unified Scheduler + KV Cache Manager (BlockPool)"]
    EC -->|"调度指令 (SHM / Broadcast)"| W0["Worker 0 (GPU/NPU 0)<br/>ModelRunner + Piecewise Graph"]
    EC -->|"调度指令 (SHM / Broadcast)"| W1["Worker 1 (GPU/NPU 1)<br/>ModelRunner + Piecewise Graph"]
    W0 <-->|"NCCL / HCCL (TP AllReduce)"| W1
    W0 -->|"采样后的 Token IDs"| EC
```

**一条请求在 vLLM V1 里的完整生命闭环**：
1. **API Server 进程**：接收 HTTP 请求 → Tokenize 成 `token_ids` → 通过 ZMQ 发给 `EngineCore`（完全不抢占 `EngineCore` 的 Python GIL！）。
2. **`EngineCore` 进程（tight loop）**：
   - `Prefix Lookup`：查 Hash 表，看前缀 KV Block 是否已在显存池里命中。
   - `Schedule`：按统一的 **Token Budget** 决定本轮 Step 要跑哪些请求、每个请求跑多少个 Token，分配物理 KV Block。
   - `Execute`：把极简的 `SchedulerOutput`（仅发送增量 diff，减少跨进程序列化开销！）发给各个 Worker；并且 **Async Scheduling** 允许 CPU 在等 GPU/NPU 算第 $t$ 步时，就已经提前排好第 $t+1$ 步的调度计划！
3. **Worker 进程（ModelRunner）**：
   - 将本轮所有请求的输入 token **拍平成 1D 张量**，构造 Attention Metadata（`slot_mapping`、`block_tables`、`seq_lens`）。
   - 跑前向（Piecewise CUDA Graph / 昇腾 ACLGraph + PagedAttention / FlashAttention）。
   - 执行采样（Top-k / Top-p / Temperature），把新生成的 Token ID 传回 `EngineCore` → ZMQ 推回 API Server 增量 Detokenize 并 SSE 流式返回用户。

---

### 4.2 核心技术 1：PagedAttention 与 BlockTable（彻底消灭 KV 显存碎片）

#### 为什么传统框架显存利用率不到 40%？
假设模型最大上下文 `max_model_len = 4096`，请求 A 实际只生成了 200 token，传统系统必须提前按 4096 连续预分配 KV Cache：
1. **内部碎片**：给未来的 token 提前占了坑（3896 个坑白占着，别人不能用）。
2. **外部碎片**：不同请求释放后留下东一块西一块的空洞，凑不出大块连续显存。

#### PagedAttention 的精妙设计（类比 OS 虚拟内存分页）
vLLM 启动时先用一次 Dummy Run 探测峰值激活显存，把剩余的 **90% 空闲显存（`gpu_memory_utilization=0.9`）一次性预分配成一个巨大的全局连续显存池（KV Cache Pool）**，切成成千上万个固定大小的 **Physical Block**（默认 `block_size = 16` tokens）。

```mermaid
flowchart LR
    subgraph ReqA["请求 A 的逻辑视图 (Logical Blocks)"]
        LA0["Block 0: tokens 0..15"]
        LA1["Block 1: tokens 16..31"]
        LA2["Block 2: tokens 32..36 (已用5/16)"]
    end
    subgraph BT["Block Table (页表)"]
        M0["0 -> Phys #7"]
        M1["1 -> Phys #1"]
        M2["2 -> Phys #14"]
    end
    subgraph Pool["全局物理显存池 (Physical KV Blocks)"]
        P1["Phys #1 (Req A-1)"]
        P7["Phys #7 (Req A-0, 共享前缀 Ref=2)"]
        P14["Phys #14 (Req A-2)"]
    end
    LA0 --> M0 --> P7
    LA1 --> M1 --> P1
    LA2 --> M2 --> P14
```

- **单 Block 显存精确手算（面试高频考题！）**：
  以 **Llama-3-70B** 为例（$L=80$ 层，GQA $n_{\text{kv}} = 8$ 个 KV Head，每个 Head 维度 $d = 128$，BF16 每元素 2 字节）：
  - **单个 Token 的 KV Cache 大小**：
    $$2\text{ (K和V)} \times L \times n_{\text{kv}} \times d \times 2\text{ Bytes} = 2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ Bytes} = \mathbf{320\text{ KB/token}}$$
  - **1 个 Physical Block（16 tokens）**：$16 \times 320\text{ KB} = \mathbf{5\text{ MB}}$。
  - **对比无 GQA（MHA, $n_{\text{kv}}=64$）**：会大 8 倍（2.5 MB/token）！这就是为什么 GQA 和 DeepSeek **MLA（低秩压缩潜向量，KV 压到原来的 ~1/10~1/20）** 是推理大吞吐的命脉！
- **内核怎么算非连续内存上的 Attention？**
  - 写 KV 时：通过 `slot_mapping` 数组（长度等于当前 batch 的 token 总数），直接把第 $i$ 个 token 的 K/V 写到对应物理块内的槽位 `phys_block_id * block_size + block_offset`。
  - 读 KV 做 Attention 时：PagedAttention / FlashAttention-Paged Kernel 根据该请求的 `block_tables[req_id][logical_blk]` 查表拿到物理块地址，**以 Block 为粒度循环搬进 SRAM/UB 做 Tiling + Online Softmax**！
- **免费衍生能力：Copy-on-Write (CoW)**
  - 当做 Beam Search 或 Parallel Sampling（同一条 Prompt 生成 $N$ 条回答）时，所有候选分支的逻辑块直接指向**同一个物理块**（`ref_count += 1`），只有当某分支要往最后一个未满的共享块里追加新 token 时，才触发一次单块拷贝并修改页表。
- **碎片率**：每条序列最多只浪费最后一个未填满的 Block，理论显存浪费压到 **< 4%**！

---

### 4.3 核心技术 2：Continuous Batching 与 1D Ragged Tensor 拍平

- **Static Batching 的痛点**：一个 Batch 里 4 条请求，3 条生成 20 个字就结束了，第 4 条要写 2000 字长文，前面 3 个槽位只能干等，算力和显存白白闲置。
- **Continuous Batching（Iteration-Level Scheduling）**：调度粒度从“请求级”细化到 **“单步 Forward（Iteration）级”**。第 20 步结束时那 3 条请求立刻退出并释放 KV 物理块，第 21 步立刻塞入 3 条新请求！
- **面试官最爱追问的工程细节：“不同请求长度不一样（有的 Prefill 512 token，有的 Decode 1 token），怎么拼成一个 Batch 喂进模型而不靠 Padding 浪费算力？”**
  - **答案：1D Ragged Tensor（变长拍平）**！
  - 假设本轮有 Req1（Prefill 512 tokens）、Req2（Decode 1 token）、Req3（Decode 1 token）。vLLM **不会** Pad 成 `[3, 512]`！而是直接把它们拼成一个一维 token 序列 `input_ids` 形状为 `[514]`，经过 Embedding 后变成 `[514, hidden_dim]`。
  - 对于 **RMSNorm、QKV Projection、RoPE、FFN、O Projection** 这些逐 token 独立的层，它们根本不在乎这 514 个 token 属于哪条请求，直接做一次超高效率的大矩阵乘 `[514, h] × [h, 4h]`！
  - 只有到了 **Attention 层**，才通过元数据 `cu_seqlens`（前缀和边界 `[0, 512, 513, 514]`）和 `block_tables` 告诉 Attention Kernel 哪些 token 彼此可见，各算各的互不干扰！

---

### 4.4 核心技术 3：Chunked Prefill + V1 统一 Token-Budget 调度器

#### 为什么光有 Continuous Batching 还会出事故？
假设此时有 50 个用户正在流畅地看打字机输出（Decode，每步只需 15ms），突然闯进来一个用户扔了一篇 16K 字的 PDF（Prefill 需要 800ms）。
- 如果 **Prefill 优先**：50 个用户的屏幕会突然卡死 800ms（**ITL/TPOT 剧烈抖动，违背延迟 SLO**）。
- 如果 **Decode 优先**：新来的长文本请求要等半天才能吐出第一个字（**TTFT 爆炸 / 饥饿**）。

#### 解法：Chunked Prefill（分块预填充）+ 混批搭便车（Piggybacking）
设定每步最大计算 Token 预算（例如 `max_num_batched_tokens = 2048`）：
1. 正在 Decode 的 50 个请求每人拿 1 个 token 预算（共占 50 个）。
2. 剩下的 `2048 - 50 = 1998` 个预算，分给那个 16K 的长 Prefill 请求，把它切成 **Chunk 1（0..1997）**，和 50 个 Decode token **拼在同一次 Forward 里一起算**！
3. **双赢的物理本质（回到 Roofline！）**：
   - 原本 50 个 Decode token 的线性层算术强度只有 50，属于严重的 Memory-bound，权重从 HBM 读出来一次只算了 50 行，**算力大部分浪费了**。
   - 现在顺手“搭便车”把 1998 个 Prefill token 拼进来，权重同样只从 HBM 读一次，却一口气算了 2048 行，**几乎不怎么增加单步延迟就白嫖出了巨量 Prefill 算力**，同时稳住了 50 个用户的 ITL！

#### vLLM V1 调度器的神级简化
在 V1 中，引擎彻底不再区分“这是一轮 Prefill 还是 Decode”！调度器对每个请求只维护两个整数：`num_computed_tokens` 和 `num_prompt_tokens + num_output_tokens`，每轮调度只输出一个极简字典：
```python
num_scheduled_tokens = {
    "req_1": 1,     # 正在 Decode，本轮算 1 个 token
    "req_2": 1,     # 正在 Decode，本轮算 1 个 token
    "req_3": 512,   # 新来长 Prompt 的一个 Chunk，本轮算 512 个 token
}
```
**如果显存耗尽触发抢占（Preemption）怎么办？**
- V0 支持两种抢占：`Swap`（把 KV 通过 PCIe 拷到 CPU 内存）和 `Recompute`（直接丢弃 KV，以后重算）。
- **V1 默认采用 Recompute**：因为在现代高算力卡 + Chunked Prefill 下，PCIe 带宽往往成了瓶颈且代码极其复杂；直接释放物理块、等有空间再按 Chunk 重算不仅更简单，综合吞吐往往更高！

---

### 4.5 核心技术 4：Automatic Prefix Caching（APC 自动前缀缓存）

多轮对话、System Prompt、RAG 共同文档、Agent 循环调用中，大量请求共享极长前缀。如果每次重算 Prefill，TTFT 和算力都极其浪费。

- **如何保证匹配绝对准确？—— 链式哈希（Hash Chaining）**
  每个填满的 KV Block（如 16 tokens）的 Key 不是单块哈希，而是把前一个块的哈希拼进来：
  $$\text{hash}(B_k) = \text{Hash}\Big(\text{hash}(B_{k-1}),\; \text{tokens}[16k : 16(k+1)],\; \text{LoRA\_id / MM\_hash}\Big)$$
  > 为什么必须链式？因为因果注意力下，第 $k$ 个块的 K/V 取决于**前面所有 0..$k-1$ 块的上下文**！哪怕第 10 块文字一样，只要第 1 块不同，它的 KV 值就完全不同。
- **零拷贝淘汰机制（RefCount + LRU + Lazy Eviction）**：
  - 请求结束释放物理块时，**并不擦除显存内容**，只把该物理块的 `ref_count` 减到 `0`，然后挂到全局 **Free Queue（按 LRU 排序的双向链表）** 尾部，同时保留哈希表里的映射！
  - 如果新请求在它被覆盖前到来且命中了哈希，只需 `ref_count += 1` 并从 Free Queue 摘出来——**0ms 瞬间复活，直接跳过 Prefill**！
  - 如果显存紧缺需要分配新块，就从 Free Queue 头部摘下最久未用的块，顺手删掉它旧的哈希表项（Lazy Eviction）。
- **V1 的“零开销”工程细节**：所有查找和 LRU 维护都是 $O(1)$ 数据结构，因此即便命中率为 0%，CPU 开销也几乎可忽略，V1 默认全局开启。

---

### 4.6 核心技术 5：消灭 Python/Launch 瓶颈——`torch.compile` + Piecewise CUDA Graph（昇腾 ACLGraph）

- **问题根源**：Decode 阶段（尤其小 Batch + 小/中等模型）单次 GPU Kernel 实际运行可能只有 **10~30 微秒**，但 Python 逐行调用 PyTorch 算子下发（Kernel Launch）一次就要 **10~20 微秒**！结果就是 **CPU Bound**，GPU 跑一会歇一会。
- **传统 CUDA Graph 的死穴**：CUDA Graph 要求把整段算子流提前“录”成一个静态执行图，之后 CPU 只需 1 次 Launch 就能回放整张图。但大模型推理里：
  1. 每次 Batch 的 `num_tokens` 在变（可通过分桶 Padding 到预设尺寸如 `[1, 2, 4, 8, 16, ..., 512]` 解决）。
  2. **Attention 算子极其动态**（每条请求的上下文长度、Block Table 都在变，很多 FlashAttention / Chunked Prefill 变体无法直接完整录进静态 Graph）。
- **vLLM V1 的终极方案：`torch.compile` + Piecewise CUDA Graph**：
  1. 先用 `torch.compile`（TorchDynamo + Inductor）把相邻小算子（如 RMSNorm + Residual Add + Quantization）自动融合成大算子。
  2. **按 Attention 层把计算图“切段（Piecewise）”**：
     - 两个 Attention 之间的静态算子块（O_Proj → Residual → RMSNorm → FFN → Residual → RMSNorm → QKV_Proj）完全只依赖 `total_num_tokens`，**全部录成静态 CUDA Graph**！
     - 遇到动态的 **Attention 层** 时，跳出静态图，用动态 Eager Kernel 算完，再无缝跳进下一段静态 Graph！
  3. **映射到华为昇腾**：在 `vllm-ascend` 中，这正是通过 **ACLGraph（昇腾静态图捕获回放）** 配合 CANN 自定义融合大算子（如 `npu_fused_infer_attention_score` / `npu_add_rms_norm`）来实现的！因为 NPU 对 Host 侧下发延迟比 GPU 更敏感，**开启 ACLGraph 往往能直接带来 30%~100% 的 Decode 端到端加速**！

---

### 4.7 核心技术 6：Quantization 与 Speculative Decoding（硬刚显存带宽墙）

- **量化（Quantization）**：Decode 受限于 HBM 搬权重，把权重从 FP16（16-bit）压到 **W8A8（INT8 / FP8）** 或 **W4A16（AWQ / GPTQ）**，单步搬运字节数直接砍半甚至砍成 1/4，理论上 Decode 速度直接翻倍~4 倍！（详细量化算法见你本地 [quantization_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/quantization_tutorial.md)）。
- **投机解码（Speculative Decoding / EAGLE / DeepSeek MTP）**：
  - **第一性原理**：Decode 时 `batch=1`（算 1 个 token）和 `batch=5`（并行验证 5 个候选 token）搬运的权重字节数**完全一样**，耗时几乎相同！
  - 用一个极小的 Draft Model（或挂在最后一层 Hidden State 上的轻量级 **EAGLE / MTP Head**）快速草拟 $K$ 个 token，再让大模型 **1 次前向并行验证**这 $K+1$ 个位置，用拒绝采样保证**输出分布数学上严格无损**！平均每次大模型前向能一口气吐出 2~4 个 token，极大降低 TPOT！

---

### 4.8 核心技术 7：从单机到超节点——PD 分离、`vllm-ascend` 与 CloudMatrix384

#### 1. 为什么超大规模必须做 PD 分离（Prefill-Decode Disaggregation）？
把 Prefill（算力密集型，追求吞吐与 TTFT）和 Decode（带宽/显存密集型，追求低 TPOT）死绑在同一张卡上，永远存在资源干扰和并行策略冲突（例如 Prefill 喜欢小 TP/高并发，而 MoE 的 Decode 喜欢超大 EP 让每个专家权重独占 HBM 减少搬运！）。
- **做法**：物理拆分成 **P 节点集群** 和 **D 节点集群**。P 节点算完 Prompt 生成 KV Cache 后，通过高速网络（RDMA / NIXL / 华为 UB XCCL）**直写（KV Transfer）**到 D 节点的显存池中，D 节点接管后续所有 Decode！
- **Break-even 条件（面试加分点！）**：PD 分离并非无条件加速！必须满足 **KV 传输耗时 < 混部干扰省下的时间**，并且靠层间流水（算完第 $l$ 层 KV 立刻异步发走，不等全模型算完）把传输藏在 Prefill 计算后面。

#### 2. `vllm-ascend` 是如何让 vLLM 跑在华为昇腾上的？（必看插件机制）
vLLM 社区为了不让主仓被各种芯片的 `if npu / if tpu` 污染，设计了 **Hardware Pluggable Architecture（RFC 硬件插件机制）**：
- `vllm-ascend` 作为独立包安装，通过 Python `entry_points` 注册 `AscendPlatform`：
  1. **Platform 层**：拦截设备探测、内存查询、分布式后端选择（把 `nccl` 切换为 `hccl`）。
  2. **Worker & ModelRunner 层**：接管 `torch_npu` 初始化、KV Cache 显存布局适配（NPU 某些算子偏好 **NZ 分形格式** 或特定对齐以打满 Cube/Vector 带宽）、以及 **ACLGraph 分段图捕获**。
  3. **Attention Backend & Custom Ops 层**：把 FlashAttention / PagedAttention 替换为 CANN 高性能融合算子（`torch_npu._npu_paged_attention` / `npu_fused_infer_attention_score` / MLA 专用融合算子 / MoE Grouped Matmul），把量化替换为昇腾 W8A8 / W4A8 算子。
  4. **PD 分离与大 EP 扩展**：对接华为 **Mooncake / LLM-DataDist / HCCL / XCCL** 做跨机 KV Cache 传输与大规模专家并行。

#### 3. 昇腾面试终极亮点：CloudMatrix384 + xDeepServe 到底牛在哪？
结合前文提到的两篇 2025 华为官方论文（arXiv:2506.12708 & 2508.02520）：
- **硬件破局**：单颗 910C 对比单颗 B200 仍有代差，华为用**系统工程以网强算**——通过 **Unified Bus (UB)** 把 **384 颗 910C + 192 颗鲲鹏 CPU** 拉成一张全对等的高速互联超节点（Scale-up 域比 NVL72 的 72 卡大 5 倍多！）。
- **推理架构红利**：
  - 可以给 DeepSeek-R1（256 路由专家）直接开出 **EP320（甚至每个专家独占 1 张 NPU Die！）**，外加动态冗余专家拷贝（热门专家多放几份副本），彻底消除 MoE Decode 时的权重重复读取和负载不均！
  - 基于 UB 内存语义通信（**XCCL**），PD 分离的 KV 传输以及 Attention-MoE 分离（**xDeepServe / Transformerless**）延迟降到微秒级，跨卡访问全局 DRAM 池做 Prefix Cache 成为现实！

---

## 五、4 周学习与华为昇腾面试冲刺路线

### 周计划（理论 + 源码 + 手算三线并进）

| 阶段 | 核心目标 | 每日实操动作 |
|---|---|:--|
| **第 1 周：硬件直觉 + 分布式训练底盘** | 吃透 Roofline、集合通信、5D 并行 | 1. 精读《How to Scale Your Model》前 4 章 + 本地 [distributed_training_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/distributed_training_tutorial.md)<br/>2. 亲手默推 70B Dense 与 MoE 在不同并行配置下的显存/通信量公式 |
| **第 2 周：vLLM 源码与推理引擎闭环** | 真正看懂一个生产级引擎怎么写 | 1. 结合本地 [llm_inference_serving_tutorial.md](file:///Users/jushaobo/Desktop/面试/ARIS-in-AI-Offer/docs/tutorials/llm_inference_serving_tutorial.md) 与本文第四章<br/>2. **Clone `vllm` 源码重点读 4 个文件**：`v1/core/sched/scheduler.py`、`v1/core/kv_cache_manager.py`、`v1/engine/core.py`、`v1/worker/gpu_model_runner.py` |
| **第 3 周：华为昇腾软硬件栈专项突破** | 建立“昇腾原生”视角 | 1. 读 `vllm-project/vllm-ascend` 的设计文档与 `NPUModelRunner` / `AscendAttentionBackend` 源码<br/>2. 读昇腾 CANN & Ascend C 架构文档（理解 AIC/AIV 1:2、GM→L1→L0/UB、TQue 流水线）<br/>3. 精读 CloudMatrix384（arXiv:2506.12708）与 `MindSpeed` 特性文档（MC2、DualPipe） |
| **第 4 周：模拟拷打 + 手撕算子/算法** | 把知识变成面试场上的碾压级表达 | 1. 白板演练下面的 8 道高频连环追问<br/>2. 手写简化版代码：Mini PagedAttention BlockAllocator、Online Softmax、Ring AllReduce 逻辑、1D Ragged Batch Scheduler |

---

### 华为昇腾 AI Infra 高频面试“连环追问”清单（自检验收）

> [!TIP]
> 真正掌握的标准不是“听过概念”，而是能按 **“结论 → 第一性原理/公式 → 工程取舍 → 昇腾/vLLM 真实落地”** 四步扛住面试官 3 轮以上深挖：

1. **【显存与并行手算】** 给你 64 张 64GB 昇腾 910B（8 机 × 8 卡），要训练 Llama-3-70B（`seq_len=8192`），你如何选 DP / TP / PP / SP / ZeRO / Recompute 的组合？请现场算一遍每张卡的静态显存、激活显存和每层通信量。
2. **【流水线演进】** GPipe、1F1B、Interleaved 1F1B、Zero-Bubble、DualPipe 各自优化了什么指标？付出了什么代价？DualPipe 为什么特别契合 MoE 模型？
3. **【昇腾硬件微架构】** 昇腾 910B/910C 的达芬奇架构和 NVIDIA GPU SM 最大的区别是什么？AIC 和 AIV 分离（1:2）给写 FlashAttention 这类融合算子带来了什么挑战，怎么用 CV 流水和 Double Buffer 解决？
4. **【vLLM 内存管理】** PagedAttention 的 BlockTable 是如何工作的？`block_size` 设太大或太小（比如 4 vs 128）分别有什么坏处？Prefix Caching 为什么要做链式哈希？如果请求全命中 Prefix Cache，第一个输出 token 是怎么生成的？（提示：没有最后一层的 logits，必须重算最后 1 个 token！）
5. **【vLLM 调度与 V1 重构】** 解释 Chunked Prefill 为什么能在提升吞吐的同时降低 Decode 的 TPOT 抖动？vLLM V1 相比 V0 做了哪些最核心的架构精简？为什么 V1 要用 Piecewise CUDA Graph（昇腾上是 ACLGraph）而不是全图 Graph？
6. **【MoE 与超节点推理】** 为什么说 MoE 推理（如 DeepSeek-R1 671B）天然适合 **PD 分离 + 超大 EP**？华为 CloudMatrix384 是如何利用 UB 总线把这一点做到极致的？如果某个专家突然成为热点导致长尾延迟，系统层怎么缓解？（提示：动态冗余专家副本 EPLB + 负载均衡调度）
7. **【性能调优排障】** 线上推理服务突然出现 P99 延迟飙升（TTFT 和 TPOT 都变差），或者千卡训练 MFU 跌了一半，你怎么系统地分层定位？在昇腾上会看哪些工具和指标？（提示：区分排队时间 vs 服务时间；Profiling 看 Host Dispatch Gap、HCCL 暴露、慢卡/降频、KV Preemption 率）
8. **【跨硬件迁移坑点】** 把一个在 NVIDIA GPU 上跑得很好的训练/推理脚本（如 PyTorch + vLLM）迁移到昇腾 NPU 上，通常会在哪 5 个地方掉性能或踩坑？（提示：隐式 Host-Device 同步、动态 Shape 导致频繁编译/图重捕获、小算子下发瓶颈、算子不支持回退 CPU、FP16/BF16 精度溢出与 HCCL 拓扑未对齐）
