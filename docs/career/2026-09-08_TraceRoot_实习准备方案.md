# TraceRoot 实习准备与投递方案

核对日期：2026-09-08。源码快照：`af6c414d5124c6986e9947d3e3fcf0a6b933a8e2`。

当前已完成：公开岗位与源码阅读、两个代码评分器反例的本地验证。尚未运行真实模型、部署 TraceRoot、提交 issue / PR 或联系招聘方。下面的作品、排期与简历新增项目均为建议，不是已完成经历。

## 1. 投递判断

值得尝试。建议定位为“有多模态后训练与评测经验、向 Agent 可靠性工程延伸的候选人”。现有 Judge、证据校验、异步评分和限流重试经验可以迁移；需新增可核验的工具调用、轨迹记录、回归评测和工程交付证据。

公开 [Software Engineering Intern 岗位](https://www.ycombinator.com/companies/traceroot-ai/jobs/RCbNRRq-software-engineering-intern) 将 React、TypeScript、Node.js 全栈交付列入要求，将多 Agent、LLM 编排及可观测性列为加分项。因此，补 Agent 项目有帮助，但不能据此声称已经满足全栈经历要求。可主动询问是否接受偏 Python / AI 评测的实习分工。

同一岗位标题区域写着 San Francisco / Remote，正文却要求每周至少三天与创始人线下工作。需确认是否接受中国境内全远程、所需时区重叠及实习时间。这是页面信息矛盾，不能推断为全球远程。用户如有另一份招聘说明，应以该说明与招聘方最新回复校准。

## 2. 项目在做什么

[官方 README](https://github.com/traceroot-ai/traceroot) 描述的产品闭环是：

```text
Agent 执行 → 记录模型与工具调用轨迹 → 检测失败
         → 结合源码与 GitHub 历史分析根因 → 修复 → 用评测验证
```

从已读源码看，Python 后端使用 FastAPI / Celery；Web 界面使用 Next.js / React；Agent 运行时和检测逻辑有大量 TypeScript。不要因为目录叫 frontend 就把其中的 worker 和 Agent 当成纯 UI。

优先阅读这些入口：

| 入口 | 应看懂什么 |
|---|---|
| [Python Agent eval 示例](https://github.com/traceroot-ai/traceroot/tree/af6c414d5124c6986e9947d3e3fcf0a6b933a8e2/examples/python/agent-eval) | 工具 Agent、四个固定数据任务、代码评分和 Judge 如何连接 |
| [Scorer 文档](https://github.com/traceroot-ai/traceroot/blob/af6c414d5124c6986e9947d3e3fcf0a6b933a8e2/docs/evals/scorers.mdx) | 评分输入、阈值、方向、Judge 与测试替身 |
| [Detector 执行](https://github.com/traceroot-ai/traceroot/blob/af6c414d5124c6986e9947d3e3fcf0a6b933a8e2/frontend/worker/src/detection/sandbox-eval.ts) | 轨迹上下文、结构化结果、超时、重试、成本累计 |
| [Agent 运行入口](https://github.com/traceroot-ai/traceroot/blob/af6c414d5124c6986e9947d3e3fcf0a6b933a8e2/frontend/ee/agent/src/agent.ts) | 会话状态、工具注册、模型选择、流式事件与结束处理 |

这里的 self-improving 产品叙述不等于已经在训练模型权重。当前求职切入点是应用行为、评测与运行系统的改进，不能直接写成 Agent RL 经历。

## 3. 现有经历如何对接

依据本仓库 `2026-09-05_多模态后训练_简历核对稿.md`；该稿的任职日期和部分成果仍需本人核对，本次没有重新审计远程实验。

| 现有经历 | 可迁移到 TraceRoot 的能力 | 简历表达边界 |
|---|---|---|
| Intent Caption 的证据召回、事实验证与 Judge | Agent 任务成功判定、grounding、Judge 校准 | 保留原项目名称，不能改称多 Agent 系统 |
| 分组 Judge、流式奖励提交、限流重试 | 异步评测、失败隔离、超时和成本管理 | 写自己实际负责且能解释的模块 |
| 固定评测设置、源样本划分、回归检查 | 防止评测污染、比较 Agent 版本 | 展示样本 ID、有效分母与失败样例 |
| ForestPrune 的证据与压缩思路 | 长轨迹上下文筛选的研究思路 | 新任务需重新实验，不能沿用视觉压缩指标 |

可立即使用的 Intent Caption 表述草稿：

> 面向多模态生成构建证据召回、事实准确性与意图相关性联合评测；实现分组 Judge、流式奖励提交与限流重试，通过固定样本与评测设置分析质量变化和失败模式。

项目负责人、模型规模、训练成果及任职日期仍沿用核实后的原始口径。

## 4. 已验证的具体切入点：评测示例会漏掉实体对应关系

这是四样本入门示例的评分边界，不代表整个平台或生产 Detector 存在同样问题。

源码中：

- `calls_expected_tools`：比较期望工具名和实际工具名集合，未校验参数、次数、顺序与结果。
- `reports_expected_facts`：检测回答中是否出现期望数字，未绑定实体、关系或否定语义。
- 名为 `answer_is_grounded` 的 Judge 提示词要求回答给出具体数字；其模板没有传入 `expected`，当前 Agent 输出也没有工具返回证据。尚未实际调用这个 Judge，不能断言它在以下反例中的输出。

固定测试数据为 NVDA = 495.20、MSFT = 378.90。这些是合成示例值，不是实时行情。

将答案人为构造为 `NVDA costs 378.90 dollars and MSFT costs 495.20 dollars.`，工具名记录为 `get_stock_price`，得到：

| 构造反例 | calls_expected_tools | reports_expected_facts |
|---|---:|---:|
| 对调 NVDA 与 MSFT 对应的数字 | 1.0 | 1.0 |
| 回答 NVDA 不是 495.20，而是 999.00 | 1.0 | 1.0 |

验证方式：用 Python AST 从原文件提取这三个纯函数（包括 `mentions`），移除 SDK 装饰器后执行，不导入 SDK、不调用模型。这只证明函数的评分行为；不是完整 `evaluate()` 结果，也没有测得真实 Agent 的误判率。

复现脚本：`traceroot_eval_counterexamples.py`，运行时传入 TraceRoot checkout 路径：

```bash
python3 docs/career/traceroot_eval_counterexamples.py /private/tmp/traceroot-review-20260908
```

适合讨论的小贡献：为示例增加实体—数值与工具参数负例；明确区分“回答具体”与“证据支持”；同步 Python / TypeScript 示例的评分语义和数据。应先查已有 issue / PR，不能假设维护者愿意扩大入门示例。

## 5. 推荐作品：可观测的工具 Agent 与故障回归评测

先做一个小而完整的作品，建议按 7–10 天、每天约 2–3 小时作为初版排期假设；不是工时承诺。近期需要投递时，可以先联系，再补交作品。

复用固定数据查询 Agent 的业务结构，制作独立的可靠性评测示例。使用公开或合成数据，不依赖内部项目数据。不要仅运行四样本示例就把整套平台写成个人开发。

```text
用户问题
  → LLM 选择工具与参数
  → 执行查询 / 计算
  → 返回观察，模型决定继续还是结束
  → 输出答案和证据引用
  → TraceRoot 记录模型与工具 spans
  → 代码检查 + Judge → 失败归类 → 修改 → 固定集合回归
```

最小实现范围：

1. 一个 Agent、两个工具，明确最大步骤数、超时、重试预算和结束条件。
2. 保存完整工具调用记录：名称、参数、输出、错误、顺序与调用 ID。工具名去重集合不足以做轨迹评测。
3. 增加五类场景：正常完成、错误参数 / 未知对象、工具超时或错误、证据与答案不一致、重复调用耗尽预算。每类先做少量案例，稳定后扩至约 30–50 个独立任务。
4. 能确定的事实用程序校验；开放文本采用证据约束的 Judge，再人工复核误判。评估未知对象或工具失败时，合理说明无法回答应视任务定义判断，不能一律因拒答判失败。
5. 对至少一种实际观察到的失败做修复，比较同一固定集合的前后版本。可增加一个简单的 TypeScript 结果页，展示失败类别、案例轨迹、版本差异，补充岗位要求的交付证据。

交付物：独立仓库、英文 README、一条运行命令、原始逐案例结果、三分钟 Demo、至少一组失败→修复→回归的真实记录。开源 PR 可作为额外证据，其提交和合并状态分别表述。

指标必须分开：

- 任务成功率 = 成功的独立任务数 / 发起的独立任务数；任务超时计失败，并单列数量。
- 工具参数合法率 / 正确率；轨迹完成率与任务成功率不是同一个指标。
- Judge 在人工标注子集上的 Precision / Recall 与误判样例；Judge 出错或未评分单列，不能视为通过。
- 每任务模型与工具调用数、token、成本与耗时；成本包含失败尝试和重试。若重跑同一题，报告题目数和重复次数，不能把重复结果当成新增独立样本。

这是一次小规模工程验证，不用于宣称生产可靠性或通用 benchmark 排名。

## 6. 进阶方向：保留故障证据的轨迹上下文压缩

当前 Detector 在 `sandbox-eval.ts` 中对 `spansJsonl` 采用前 150,000 字符截断。注释明确把更智能的压缩列为未来改进，说明当前实现是有意的简单方案，并不自动意味着需要提交重构 PR。

可作为第二阶段独立实验：比较相同上下文预算下的头部截断、尾部截断、故障 span 与父子链优先保留，测量故障检测和根因定位效果、证据保留率、token 成本。先验证关键证据在尾部或跨 span 时是否真实受损，再讨论上游需要。

这与你的压缩研究有思路联系，但文本 trace 与视觉 token 是不同任务。不要一开始引入 GRPO 训练或复杂多 Agent 架构；先建立可比较的 baseline。

## 7. 排期与投递材料

| 阶段 | 工作 | 可核验结果 |
|---|---|---|
| 第 1–2 天 | 看懂、复现评分反例，运行最小真实 Agent，联系确认岗位 | 能解释完整输入到输出链路；一条真实 trace |
| 第 3–5 天 | 完整工具记录、故障注入、30–50 题初版 | 数据版本、负例、逐题结果；有效题数按实际填写 |
| 第 6–7 天 | 修复一种失败模式，人工校准 Judge | 相同集合前后比较；错误与未评分数量 |
| 第 8–10 天 | 简单结果展示、README、Demo、聚焦贡献 | 可运行作品；若提交 PR，记录真实状态 |

完成后才可新增的简历项目模板：

**Agent Reliability Lab｜工具调用 Agent 的可观测性与回归评测｜个人项目**

- 基于【实际采用框架】构建工具调用 Agent，接入 TraceRoot 记录模型与工具轨迹，实现参数校验、超时处理与步骤预算。
- 构建【实际 N】个独立任务的故障评测集，以结构化事实和工具证据校验替代单纯数字命中，并通过人工标注评估 Judge 误判。
- 针对【实际失败机制】完成修复，在固定评测集合上将【指标】从【A】改善至【B】，记录调用成本与回归案例；【PR 链接与真实状态，可选】。

没有真实结果前，不填提升数字，不写“已合并”“生产落地”“核心贡献者”。新项目置于简历前部，Intent Caption 紧随其后；科研压缩为能展示研究与评测能力的短条目。

## 8. 英文联系草稿

建议本人理解上述源码与复现后使用；检查实习经历口径，并替换作品链接与可投入时间。此稿未发送。

Subject: Software Engineering Internship — Agent Evaluation & Reliability

Hi Xinwei,

I'm an AI master's student at Xiamen University with experience in multimodal model evaluation, LLM-as-a-judge, and asynchronous reward pipelines during my internship at ByteDance.

I've been exploring TraceRoot's Python agent-eval example. One case that caught my attention is entity-value grounding: swapping the fixed NVDA and MSFT prices still satisfies the example's numeric fact matcher. I'd be interested in contributing a small, reproducible evaluation example covering tool arguments, evidence grounding, and failure recovery.

My strongest experience is in Python and model evaluation. Would an internship focused on AI evaluation or reliability be relevant to your team? I also noticed that the role is marked Remote, while the description mentions three in-person days each week. Is fully remote work from China possible, and what timezone overlap would you need?

I can share my resume and a short technical write-up. [Add an actual demo or PR link when available.]

Best,
Shaobo Ju

## 9. 开源贡献注意事项

按 [CONTRIBUTING.md](https://github.com/traceroot-ai/traceroot/blob/af6c414d5124c6986e9947d3e3fcf0a6b933a8e2/CONTRIBUTING.md) 查重、聚焦单个问题、验证相关测试。较大改动先对齐 issue；`needs approval` 标签的非豁免工作应等维护者确认。上游是否采用与何时合并不可保证，不要把等待 PR 合并作为首次联系招聘方的前置条件。

## 10. 面试必须能回答

- Agent 每一步的 messages、tool call、tool result 和停止条件是什么？
- 调用了正确的工具名，为什么任务仍可能失败？
- 答案看起来合理、数字正确出现、证据支持结论，三者有什么区别？
- 超时、重试与重复调用怎样影响成本和指标分母？
- 怎么证明修复真的有效，而不是换了题目、Judge 或统计口径？
- 哪些代码是自己新增的，哪些能力来自 TraceRoot / Agent 框架？
