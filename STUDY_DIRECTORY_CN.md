# ARIS AI 秋招学习目录

这份目录按“先打地基，再形成专项能力，最后面试输出”的依赖关系组织。**截至 2026-10-12，本地仓库包含 35 篇中英文成对的专题教程、5 篇中文项目与面试专项资料，以及 18 个教学 Python 脚本。** 专题教程通常包含 TL;DR、公式与直觉、实现或工程细节、对比与易错点，以及分级面试题（L1 / L2 / L3）。同名 `_en` 文件是英文版，`.review.json` 是审阅记录，不需要重复学习。本目录中的教程链接统一指向 `.html` 渲染版（点开即为网页），同名 `.md` 为 Markdown 源文件。

本次同步新增的重点是 **Modern Diffusion Post-Training** 和 **World Models**，分别接在 Flow Matching / 传统扩散后训练，以及 VLM / Agent / RL 基础之后。量化、3D 生成和图像生成教程也有更新，已学过时可优先回看 QAT、前馈重建与经典 DiT 的实现部分。

## 专项资料入口

1. [DouyinVL 项目指南](docs/tutorials/douyinvl_tutorial.html) — 从开源基座到抖音域 VLM，覆盖数据、CPT、后训练、Caption、稳定性排障与面试表达。
2. [CPT 数据自动配比与课程学习](docs/tutorials/cpt_auto_mixing_curriculum_tutorial.html) — 基于 278 个多模态数据源，拆解 L0–L5 分桶、桶间重配、逐 token 调度、消融实验与质量门禁。
3. [鞠少波秋招简历知识地图](docs/tutorials/resume_interview_knowledge_map.html) — 按“是什么、为什么、怎么做、如何验证、局限、个人贡献”系统拆解简历技术点。
4. [最新开源 LLM 技术报告教程](docs/tutorials/open_llm_tech_reports_tutorial.html) — 跟踪近期代表性开源模型的架构、训练与工程要点。
5. [LeetCode HOT 100 一天速记](docs/tutorials/leetcode_hot_100_tutorial.html) — 15 个母模板、100 题思路与 Python 代码、常用公式，以及最后一小时的 24 题默写清单。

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

核心面试链路：`SFT → reward/preference data → RM 或直接偏好目标 → policy update → KL/稳定性约束 → offline/online evaluation`。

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

面试时应把“模型能力”和“系统能力”分开：模型负责决策与生成，agent runtime 负责状态、工具、权限、重试、预算、观测和评估。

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

## 9. 专题博客：拓展阅读，不作为第一轮必修

1. [NVIDIA Cosmos 3：MoT 架构深度导读](docs/blogs/cosmos3_mot_guide.html) — omnimodal world model 与 Mixture-of-Transformers。
2. [Continuous DLM：表征视角](docs/blogs/continuous_dlm_representation_perspective.html) — 连续扩散语言模型与 Flow-Matching 家族。
3. [扩散 × 表征 × 流形](docs/blogs/diffusion_representation_manifold.html) — SSL、REPA、RAE、JiT、V-JEPA2 等表征路线。

## 10. 推荐学习路线

### 路线 A：LLM 算法 / Post-Training

主干 1–7 → CPT 数据自动配比与课程学习 → LoRA → RLHF/DPO/GRPO/PPO → KL → Reasoning → OPD → 评估复盘。

### 路线 B：LLM 系统 / Infra

主干 1–6 → CPT 数据自动配比与课程学习 → MoE → Distributed Training → Long Context → Quantization → KV Cache/Speculative Decoding → Inference Serving。

### 路线 C：多模态 / VLM

主干中的 Tokenization、Attention、Transformer、评估 → VLM → RAG → VAE/VQ → Diffusion Foundations → Image/Video Systems。

### 路线 D：生成模型

主干中的 Attention、Transformer、归一化、优化器 → VAE/VQ → Diffusion → Flow Matching → Image Systems（配合 DiT 代码）→ Video/3D → 传统 Post-Training → Modern Diffusion Post-Training → Distillation。现代后训练部分额外补 RLHF/GRPO。

### 路线 E：Agent

主干中的 Transformer、评估 → RAG → Agent Foundations → RLHF/GRPO → Agentic RL → Multi-Agent → Self-Evolving Agents。

### 路线 F：世界模型 / 具身智能

主干中的 Attention、Transformer、优化器、评估 → VLM → Agent Foundations + RL 基础 → World Models 的 RSSM / JEPA → Video Generation + Flow Matching → 生成式世界模型 → toy 代码验证 → 具身智能题库。

### 面试冲刺时的组合

每天并行保留一段算法练习：先复述 LeetCode 母模板，再选对应题型默写；临近面试时用最后 24 题验收。技术主线完成后，用“简历知识地图”把原理接到自己的项目、实验口径和贡献边界上，避免只记方法名。

## 11. 后续我们如何一起学

你可以直接用下面几种指令让我进入不同学习模式：

- `从 Attention 开始带我学，先讲 §0–§2，然后考我。`
- `模拟面试官，随机问 Transformer Block 的 L1，不要先给答案。`
- `检查我对 DPO 的回答，按正确性、完整性、表达和追问风险评分。`
- `把 VLM 这一篇压缩成一页复习卡。`
- `结合我的项目经历，帮我准备这道题的项目化回答。`
- `给我制定 14 天 LLM Post-Training 学习计划，每天 2 小时。`

默认学习闭环是：**讲解 → 手推/代码 → 口述 → 追问 → 错题回访**。后续可根据目标岗位、时间和已有基础，把本目录裁剪成个人路线。
