# ARIS AI 秋招学习目录

这份目录按“先打地基，再形成专项能力，最后面试输出”的依赖关系组织。**截至 2026-12-23，本地仓库包含 35 篇中英文成对的专题教程、6 篇中文项目与面试专项资料、18 个教学 Python 脚本、4 篇长文专题博客（含 RSI 12 篇双语精读库与 6 个专题讨论），以及 5 份个人求职/申博资料。** 专题教程通常包含 TL;DR、公式与直觉、实现或工程细节、对比与易错点，以及分级面试题（L1 / L2 / L3）。同名 `_en` 文件是英文版，`.review.json` 是审阅记录，不需要重复学习。本目录中的教程、博客与代码链接统一指向 `.html` 渲染版（点开即为网页），同名 `.md` / `.py` 为源文件。

本次同步（2026-12-23）新增两块重点内容：
1. **RSI（递归自我改进）作为基础建设** — 上游重磅双语长文 [RSI 为什么应当被视作基础建设？](docs/blogs/rsi_as_infrastructure.html)（28 页交互图表演示）与配套的 [12 篇论文/项目双语精读库](docs/blogs/rsi/index.html)，沿 **Harness → AutoData → AutoTraining → AutoInfra** 拆解 AI 如何参与下一代模型的数据、训练与推理内核研发。
2. **AI Infra 系统学习路线（华为昇腾 / vLLM 专项）** — 新增本地指南 [AI Infra 系统学习路线与实战拆解指南](ai_infra_ascend_vllm_guide.html)，系统衔接 Roofline 硬件直觉、NVIDIA vs 昇腾全栈对照、5D 并行与 MindSpeed、vLLM V1 / `vllm-ascend` / CloudMatrix384 拆解及 4 周面试冲刺清单。

> 💡 **快速检索卡片页**：如果想按关键词搜索、中/EN 切换或在本机勾选“已读”，也可以直接打开仓库内置总览页 [全部教程卡片索引（docs/index.html）](docs/index.html)。

## 专项资料入口

1. [DouyinVL 项目指南](docs/tutorials/douyinvl_tutorial.html) — 从开源基座到抖音域 VLM，覆盖数据、CPT、后训练、Caption、稳定性排障与面试表达。
2. [CPT 数据自动配比与课程学习](docs/tutorials/cpt_auto_mixing_curriculum_tutorial.html) — 基于 278 个多模态数据源，拆解 L0–L5 分桶、桶间重配、逐 token 调度、消融实验与质量门禁。
3. [鞠少波秋招简历知识地图](docs/tutorials/resume_interview_knowledge_map.html) — 按“是什么、为什么、怎么做、如何验证、局限、个人贡献”系统拆解简历技术点与 90 道追问。
4. [最新开源 LLM 技术报告教程](docs/tutorials/open_llm_tech_reports_tutorial.html) — 跟踪近期代表性开源模型（Kimi-K3 / DeepSeek-V4 / Qwen3.5–3.6 / LongCat-2.0）的架构、训练与工程要点。
5. [LeetCode HOT 100 一天速记](docs/tutorials/leetcode_hot_100_tutorial.html) — 15 个母模板、100 题思路与 Python 代码、常用公式，以及最后一小时的 24 题默写清单。
6. [AI Infra 系统学习路线与实战拆解指南（昇腾 / vLLM）](ai_infra_ascend_vllm_guide.html) — 覆盖全球 AI Infra 权威资料、NVIDIA vs 昇腾软硬件栈对照、5D 分布式训练与 MindSpeed、vLLM V1 / `vllm-ascend` / CloudMatrix384 深度拆解及高频连环追问。

## 0. 怎么使用这套资料

每篇建议用三遍：

1. **建立地图**：先读 `§0 TL;DR` 和对比表，能用 3 句话说清“解决什么问题、核心方法、代价是什么”。
2. **吃透机制**：精读公式、数据流和代码；亲手推一次关键公式，运行对应教学脚本。
3. **面试输出**：先口答 L1，再做 L2；L3 用来准备研究岗追问。答案遵循“结论 → 原理 → 取舍 → 工程例子”。

建议给每篇建立四项学习状态：`未学 / 已读 / 能复述 / 能追问`。真正完成的标准不是“看过”，而是能在白板上解释、比较相邻方法并回答边界条件。

## 1. 主干必修：所有 LLM / 多模态岗位共同基础

按以下顺序学习：

1. [Tokenization / 分词器](docs/tutorials/tokenization_tutorial.html) — BPE、WordPiece、Unigram、byte-level、词表与 fertility。
2. [Attention](docs/tutorials/attention_tutorial.html) — Q/K/V、缩放点积、mask、MHA、FlashAttention、位置编码。
3. [Transformer Block](docs/tutorials/transformer_block_tutorial.html) — 残差拓扑、Pre/Post-LN、MHA/MQA/GQA/MLA、FFN 与 MoE。
4. [归一化 / 残差 / 初始化](docs/tutorials/normalization_init_tutorial.html) — LN/RMSNorm、QK-Norm、Xavier/Kaiming、深层稳定性。
5. [优化器与 LR Schedule](docs/tutorials/optimizer_lr_schedule_tutorial.html) — SGD、Adam/AdamW、warmup、cosine/WSD、梯度裁剪。
6. [LLM Pretraining Pipeline](docs/tutorials/llm_pretraining_pipeline_tutorial.html) — scaling law、数据清洗、packing、loss mask、checkpoint resume。
7. [LLM Evaluation & Benchmarking](docs/tutorials/llm_evaluation_benchmarking_tutorial.html) — pass@k、污染、judge、Bradley-Terry/Elo 与评估可信度。

完成这一阶段后，应能完整叙述：原始文本如何变成 token，token 如何经过 Transformer 训练，训练为何稳定，以及模型如何被可信地评估。

## 2. LLM 训练与对齐方向

前置：完成主干必修，尤其是优化器、预训练和评估。

1. [CPT 数据自动配比与课程学习](docs/tutorials/cpt_auto_mixing_curriculum_tutorial.html) — 278 个异构数据源如何压缩成 L0–L5 六维控制面，并自动展开为逐 token 权重 schedule。
2. [LoRA / PEFT](docs/tutorials/lora_peft_tutorial.html) — LoRA/QLoRA/DoRA/rsLoRA，参数效率与 merge。
3. [RLHF / DPO / GRPO / PPO](docs/tutorials/rlhf_dpo_grpo_ppo_tutorial.html) — 奖励模型、策略优化、偏好优化及工程取舍。
4. [KL Divergence in RLHF](docs/tutorials/kl_divergence_rlhf_tutorial.html) — KL 估计量、放置位置与梯度偏差；用于补强 RLHF 数学细节。
5. [Reasoning Models](docs/tutorials/reasoning_models_tutorial.html) — o1/R1、test-time compute、PRM、推理训练与验证。
6. [LLM On-Policy Distillation](docs/tutorials/llm_opd_tutorial.html) — MiniLLM、GKD、on-policy 数据分布与蒸馏。

核心面试链路：`SFT → reward/preference data → RM 或直接偏好目标 → policy update → KL/稳定性约束 → offline/online evaluation`。进阶可接第 9 节的 **AutoSFT / AutoRL / AutoData** 精读笔记。

## 3. LLM 架构、长上下文与训练系统方向

### 3.1 架构与上下文

1. [MoE](docs/tutorials/moe_tutorial.html) — routing、负载均衡、容量、专家并行与稀疏计算。
2. [Long Context](docs/tutorials/long_context_rope_yarn_mla_tutorial.html) — RoPE、NTK、YaRN、MLA、StreamingLLM。
3. [线性 / 稀疏注意力](docs/tutorials/linear_sparse_attention_tutorial.html) — linear attention、Mamba/SSD、DeltaNet、NSA/MoBA。

### 3.2 分布式训练与推理部署

1. [Distributed Training](docs/tutorials/distributed_training_tutorial.html) — DDP/FSDP/ZeRO、TP/PP/EP/SP 及通信代价。
2. [Quantization](docs/tutorials/quantization_tutorial.html) — PTQ / QAT、GPTQ、AWQ、SmoothQuant、PACT / LSQ、FP8/NVFP4 与精度、训练成本的权衡。
3. [KV Cache + Speculative Decoding](docs/tutorials/kv_cache_speculative_decoding_tutorial.html) — KV 显存、MQA/GQA/MLA、Medusa/EAGLE。
4. [LLM Inference & Serving Stack](docs/tutorials/llm_inference_serving_tutorial.html) — 请求状态机、PagedAttention、continuous batching、chunked prefill、PD 分离。
5. [AI Infra 系统学习路线与实战拆解指南（昇腾 / vLLM）](ai_infra_ascend_vllm_guide.html) — Roofline、达芬奇 AIC/AIV、5D 并行与 MindSpeed、vLLM V1 / `vllm-ascend` / CloudMatrix384 端到端系统实战。

这一方向要能做两类计算：训练显存/通信量估算，以及推理阶段 KV cache、prefill/decode 吞吐和延迟估算。

## 4. 多模态与检索方向

1. 先复习 [Attention](docs/tutorials/attention_tutorial.html) 与主干 Transformer。
2. [VLM / Multimodal](docs/tutorials/vlm_multimodal_tutorial.html) — ViT、CLIP/SigLIP、LLaVA、Q-Former、M-RoPE、视频 VLM 与训练 pipeline。
3. [RAG + Embedding / Retrieval](docs/tutorials/rag_embedding_retrieval_tutorial.html) — 双塔、InfoNCE、难负例、BM25/HNSW/RRF、ColBERT、GraphRAG。
4. 需要生成能力时，再接第 5 节的 VAE、Diffusion 与图像/视频生成系统。

重点不是背模型名，而是能画出视觉 encoder、projector/resampler、LLM、训练阶段与 loss 的数据流，并解释分辨率、视觉 token 数与上下文成本的关系。

## 5. 生成模型方向

### 5.1 数学与表示基础

1. [VAE / VQ-VAE / VQ-GAN / FSQ](docs/tutorials/vae_vqvae_vqgan_tutorial.html) — 连续/离散 latent、ELBO、codebook、tokenizer。
2. [Diffusion Foundations](docs/tutorials/diffusion_foundations_tutorial.html) — DDPM、score、DDIM、EDM、CFG。
3. [Flow Matching](docs/tutorials/flow_matching_tutorial.html) — vector field、概率路径、ODE 与采样。

### 5.2 系统与专项

1. [Image Generation Systems](docs/tutorials/image_generation_systems_tutorial.html) — LDM、SD/SDXL、经典 DiT 的 adaLN-Zero、SD3/FLUX、ControlNet 与图像编辑。
2. [Video Generation](docs/tutorials/video_generation_tutorial.html) — 时空建模、视频 DiT、Sora/Hunyuan/Kling/Wan/Movie Gen。
3. [3D Generation](docs/tutorials/3d_generation_tutorial.html) — NeRF、3DGS、SDS、DUSt3R / VGGT 等前馈重建、原生 mesh 与 TRELLIS / Hunyuan3D 的表示路线。
4. [Diffusion Post-Training](docs/tutorials/diffusion_post_training_tutorial.html) — DDPO/DPOK、DRaFT/AlignProp、Diffusion-DPO；先理解轨迹策略梯度、可微奖励与离线偏好优化的差别。
5. [Modern Diffusion Post-Training](docs/tutorials/modern_diffusion_post_training_tutorial.html) — Flow-GRPO、DGPO、DiffusionNFT；重点比较奖励如何进入梯度，以及 rollout 是否需要 SDE、训练是否重新加噪。
6. [Diffusion / Flow Distillation](docs/tutorials/diffusion_distillation_tutorial.html) — CM/iCT/sCM/CTM、LCM、DMD/DMD2、ADD/LADD。

学习现代扩散后训练前，先完成 Flow Matching 和 RLHF/GRPO。验收时应能画出三种方法各自的“采样 → 打分 → 构造训练数据 → 更新参数”链路，并解释 policy、old、ref 的角色。

推荐叙述主线：`像素/视频 → latent tokenizer → 噪声或概率路径 → 去噪器/向量场架构 → sampler → 条件控制 → 后训练 → 蒸馏与部署`。

## 6. Agent 方向

前置：RAG、评估和 RLHF/GRPO；如果面向 coding agent，还需理解推理 serving。

1. [Agent Foundations](docs/tutorials/agent_foundations_tutorial.html) — ReAct、planning、tool use、MCP/A2A、memory、computer use。
2. [RAG + Embedding / Retrieval](docs/tutorials/rag_embedding_retrieval_tutorial.html) — agent 的知识获取与检索地基。
3. [Agentic RL](docs/tutorials/agentic_rl_tutorial.html) — tool-use 轨迹、环境反馈、GRPO 与训练难点。
4. [Multi-Agent & Long-Horizon](docs/tutorials/multi_agent_long_horizon_tutorial.html) — 协作、debate、memory、长程规划与信用分配。
5. [Self-Evolving Agents](docs/tutorials/self_evolving_agents_tutorial.html) — skill/memory 演化、反思、自动课程与安全边界。

面试时应把“模型能力”和“系统能力”分开：模型负责决策与生成，agent runtime 负责状态、工具、权限、重试、预算、观测和评估。想了解 2026 下半年最新的 **Harness 自动优化与递归自我改进（RSI）**，继续读第 9 节的 RSI 专题与精读库。

## 7. 世界模型与具身智能

前置：VLM、Agent Foundations 与 RL 基础；读生成式世界模型前补上视频生成与 Flow Matching。

1. [World Models](docs/tutorials/world_models_tutorial.html) — 按三条技术谱系学习：RSSM / Dreamer / MuZero / TD-MPC2 的潜状态动态与决策；JEPA / V-JEPA 的表征预测；Genie / GameNGen / Cosmos 的生成式交互模拟。
2. 回看 [Video Generation](docs/tutorials/video_generation_tutorial.html) 与 [3D Generation](docs/tutorials/3d_generation_tutorial.html)，理解未来观测、动作接口和空间表示的关系。
3. README 还收录了社区维护的外部资源：**具身智能高频面试题库，413 题、8 卷**，覆盖 VLA、模仿学习、RL、世界模型、腿足控制、3D 感知、工程落地、算法与系统设计。作为独立专项题库使用。

核心验收：能说清“预测什么 → 如何接入动作 → 如何用于规划或策略学习 → 如何评估长程一致性与决策收益”。同时能解释 RSSM 的 prior / posterior、KL balancing 的停梯度，以及 JEPA 的常数表征退化解；视频画质不能替代决策能力的评估。

## 8. 可运行代码练习

代码位于 `docs/tutorials/code/`，共 **18 个 Python 脚本**；下面的链接打开仓库内的 HTML 代码阅读页，运行时使用同名 `.py` 源文件。建议先完成 10 个核心练习：

| 顺序 | 脚本 | 要验证的能力 |
|---|---|---|
| 1 | [tokenization.py](docs/code/tokenization.py.html) | BPE/Unigram/byte 映射不是只会调用 tokenizer |
| 2 | [mha.py](docs/code/mha.py.html) | 手写 MHA、causal mask，并与 PyTorch 对齐 |
| 3 | [transformer_block.py](docs/code/transformer_block.py.html) | 组装完整 block，理解每一步 shape 与残差流 |
| 4 | [normalization.py](docs/code/normalization.py.html) | LN/RMSNorm、Pre/Post-LN 梯度与初始化 |
| 5 | [optimizer_lr_schedule.py](docs/code/optimizer_lr_schedule.py.html) | AdamW 与 Adam+L2 区别、bias correction、warmup |
| 6 | [pretraining_pipeline.py](docs/code/pretraining_pipeline.py.html) | 数据 packing、loss mask 与预训练数据流 |
| 7 | [llm_eval_metrics.py](docs/code/llm_eval_metrics.py.html) | pass@k、judge/排序类评估指标 |
| 8 | [lora.py](docs/code/lora.py.html) | LoRA 初始化、缩放、merge/unmerge 与 DoRA |
| 9 | [rag_embedding.py](docs/code/rag_embedding.py.html) | 双塔 InfoNCE、BM25 与 RRF 混合检索 |
| 10 | [inference_serving.py](docs/code/inference_serving.py.html) | 推理请求、batching 与 serving 关键状态 |

专项练习按方向选择：

| 方向 | 脚本 | 要验证的能力 |
|---|---|---|
| 注意力与长上下文 | [axial_attention.py](docs/code/axial_attention.py.html)、[linear_sparse_attention.py](docs/code/linear_sparse_attention.py.html) | 轴向 / 线性 / 稀疏注意力的数据流与计算量 |
| Flow Matching | [flow_matching.py](docs/code/flow_matching.py.html) | 概率路径、速度目标与 ODE 采样 |
| 图像生成 | [dit.py](docs/code/dit.py.html)、[mmdit_block.py](docs/code/mmdit_block.py.html)、[toy_mmdit_t2i_pipeline.py](docs/code/toy_mmdit_t2i_pipeline.py.html) | 单流 / 双流 DiT、adaLN-Zero、零初始化与端到端 CFG |
| 现代扩散后训练 | [diffusion_online_rl.py](docs/code/diffusion_online_rl.py.html) | SDE 保边缘、NFT 更新方向、DGPO 权重平衡 |
| 世界模型 | [world_models_toy.py](docs/code/world_models_toy.py.html) | RSSM balanced KL、JEPA 捷径、潜动作恢复 |

代码练习的验收顺序：先写出输入 / 输出 shape，再预测断言或数值结果，最后运行并解释差异。Toy 脚本验证机制，不等同于完整模型的训练效果。

## 9. 专题博客与 RSI 精读库：前沿拓展阅读

不作为第一轮必修，但非常适合用来拉齐 2026 前沿研究视野与研究岗深挖：

1. [RSI 为什么应当被视作基础建设？](docs/blogs/rsi_as_infrastructure.html)（**2026-12 新增 · 中英双语**）— 28 页交互图表演示，从 Harness、AutoData、AutoTraining 到 AutoInfra 系统拆解递归自我改进与 AI4AI 基础设施；配套 [RSI 精读库总目录](docs/blogs/rsi/index.html)。
2. [NVIDIA Cosmos 3：MoT 架构深度导读](docs/blogs/cosmos3_mot_guide.html) — omnimodal world model 与 Mixture-of-Transformers，138 页技术报告精读。
3. [Continuous DLM：表征视角](docs/blogs/continuous_dlm_representation_perspective.html) — 连续扩散语言模型与 Flow-Matching 家族（ELF / Cola-DLM）。
4. [扩散 × 表征 × 流形](docs/blogs/diffusion_representation_manifold.html) — SSL、Consistency、REPA、RAE、JiT、V-JEPA2 等图像/视频扩散表征路线。

### 9.1 RSI 精读库（12 篇双语精读 + 6 个专题讨论）

全部收录于 [docs/blogs/rsi/index.html](docs/blogs/rsi/index.html)，每篇均含双语完整精读、侧读卡（`brief/`）与原始图表分析：

| 分组 | 编号 | 论文 / 项目 | 核心问题 |
|---|---:|---|---|
| **Harness（运行程序）** | 01 | [Meta-Harness](docs/blogs/rsi/MetaHarness_Reading_Note.html) | 研究者回查历代代码与失败轨迹时，哪些搜索策略能迁移到新任务 |
| **Harness（运行程序）** | 02 | [Harness²](docs/blogs/rsi/Harness2_Reading_Note.html) | 没有外部标准答案时如何比较候选、哪些修改经验能复用给下一题 |
| **Harness（运行程序）** | 03 | [AIDE²](docs/blogs/rsi/AIDE2_Reading_Note.html) | 改进后的研究 Agent 接管外层搜索后，能否继续递归改进自己 |
| **Data（自动数据）** | 04 | [AutoData · 网页采集](docs/blogs/rsi/AutoDataWeb_Reading_Note.html) | 从自然语言需求生成结构化采集程序与定向缓存通信（OHCache） |
| **Data（自动数据）** | 05 | [AutoData · 预训练选数](docs/blogs/rsi/AutoDataSelect_Reading_Note.html) | 用 125M 小代理模型搜索选数程序，跨尺度迁到大模型时的收益边界 |
| **Data（自动数据）** | 06 | [Autodata · 合成数据（Meta）](docs/blogs/rsi/AutoDataSynth_Reading_Note.html) | 强弱模型试答后动态改题，区分造题通过率与真实下游训练收益 |
| **Training（后训练与评测）** | 07 | [AutoSFT](docs/blogs/rsi/AutoSFT_Reading_Note.html) | 从调类别权重升级为按失败样例清洗、重写指令与补题的数据干预 |
| **Training（后训练与评测）** | 08 | [AutoRL](docs/blogs/rsi/AutoRL_Reading_Note.html) | 持续 RL 训练中如何在线识别判分错、撤销干预并从故障恢复 |
| **Training（后训练与评测）** | 09 | [TinkerBench](docs/blogs/rsi/TinkerBench_Reading_Note.html) | 用公开计分器重算 Pareto lift，拆解模型质量与成本的关系 |
| **Infra（训练与推理内核）** | 10 | [SFR-AutoInfra](docs/blogs/rsi/AutoInfra_Reading_Note.html) | 共享 GPU 集群与 MoP 并行如何支撑多路并发研究实验 |
| **Infra（训练与推理内核）** | 11 | [OpenAI × Etched](docs/blogs/rsi/Etched_Reading_Note.html) | AI 为新芯片从零写内核与优化专家内核的基准分母与真实加速换算 |
| **Infra（训练与推理内核）** | 12 | [Ultrafast-Bench](docs/blogs/rsi/UltraFast_Reading_Note.html) | 固定 8 小时内哪些工具把 Agent 尝试方案数从 15 个拉到 105 个 |

配套 6 个横向专题讨论：[01 从自动化实验到递归改进](docs/blogs/rsi/brief/Topic1.html) · [02 三种 Harness 预算对齐](docs/blogs/rsi/brief/Topic2.html) · [03 造题分差与训练信号](docs/blogs/rsi/brief/Topic3.html) · [04 三种比法三个结论](docs/blogs/rsi/brief/Topic4.html) · [05 内核加速与研究周转](docs/blogs/rsi/brief/Topic5.html) · [06 重筛补采改写归因](docs/blogs/rsi/brief/Topic6.html)。

## 10. 个人求职、面试与申博资料（Markdown 归档）

位于 `docs/career/`（个人私有资料，未渲染为公开网页，直接以 Markdown / Python 维护）：

| 文件 | 内容说明 |
|---|---|
| [多模态后训练简历核对稿](docs/career/2026-09-05_多模态后训练_简历核对稿.md) | 2027 届多模态后训练/视频理解简历内容核对版 |
| [投递与内推行动稿](docs/career/2026-09-05_投递与内推行动稿.md) | 简历口径边界、内推话术、重点岗位入口与面试复盘表 |
| [TraceRoot 实习准备方案](docs/career/2026-09-08_TraceRoot_实习准备方案.md) | Agent 可观测性与评测切入方案（配套 [traceroot_eval_counterexamples.py](docs/career/traceroot_eval_counterexamples.py)） |
| [Pine AI 面试速成](docs/career/2026-09-16_Pine_AI_面试速成.md) | Completion Agent、快慢思考、语音/Computer-use、GRPO 迁移与项目故事 |
| [2027 秋季博士申请计划](docs/career/2026-09-20_2027秋季博士申请计划.md) | 申请定位、港新与 MBZUAI 截止日期、资助覆盖比较与导师调研清单 |

## 11. 推荐学习路线

### 路线 A：LLM 算法 / Post-Training

主干 1–7 → CPT 数据自动配比与课程学习 → LoRA → RLHF/DPO/GRPO/PPO → KL → Reasoning → OPD → 评估复盘 → RSI 专题（AutoData / AutoSFT / AutoRL）。

### 路线 B：LLM 系统 / Infra

主干 1–6 → CPT 数据自动配比与课程学习 → MoE → Distributed Training → Long Context → Quantization → KV Cache/Speculative Decoding → Inference Serving → **AI Infra 系统学习路线（昇腾 / vLLM）** → RSI Infra 精读（SFR-AutoInfra / OpenAI × Etched / Ultrafast-Bench）。

### 路线 C：多模态 / VLM

主干中的 Tokenization、Attention、Transformer、评估 → VLM → DouyinVL 项目指南 → RAG → VAE/VQ → Diffusion Foundations → Image/Video Systems。

### 路线 D：生成模型

主干中的 Attention、Transformer、归一化、优化器 → VAE/VQ → Diffusion → Flow Matching → Image Systems（配合 DiT 代码）→ Video/3D → 传统 Post-Training → Modern Diffusion Post-Training → Distillation。现代后训练部分额外补 RLHF/GRPO。

### 路线 E：Agent

主干中的 Transformer、评估 → RAG → Agent Foundations → RLHF/GRPO → Agentic RL → Multi-Agent → Self-Evolving Agents → **RSI 主文与 Harness / AutoRL 精读**。

### 路线 F：世界模型 / 具身智能

主干中的 Attention、Transformer、优化器、评估 → VLM → Agent Foundations + RL 基础 → World Models 的 RSSM / JEPA → Video Generation + Flow Matching → 生成式世界模型 → toy 代码验证 → 具身智能题库。

### 面试冲刺时的组合

每天并行保留一段算法练习：先复述 LeetCode 母模板，再选对应题型默写；临近面试时用最后 24 题验收。技术主线完成后，用“简历知识地图”把原理接到自己的项目、实验口径和贡献边界上，避免只记方法名。

## 12. 后续我们如何一起学

你可以直接用下面几种指令让我进入不同学习模式：

- `从 Attention 开始带我学，先讲 §0–§2，然后考我。`
- `模拟面试官，随机问 Transformer Block 的 L1，不要先给答案。`
- `检查我对 DPO 的回答，按正确性、完整性、表达和追问风险评分。`
- `把 VLM 这一篇压缩成一页复习卡。`
- `结合我的项目经历，帮我准备这道题的项目化回答。`
- `给我制定 14 天 LLM Post-Training 学习计划，每天 2 小时。`

默认学习闭环是：**讲解 → 手推/代码 → 口述 → 追问 → 错题回访**。后续可根据目标岗位、时间和已有基础，把本目录裁剪成个人路线。
