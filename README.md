# TrainPilot

本项目是基于minimind的自学习开发项目，目的是从零开始构建一个轻量级语言模型，为用户提供规模训练中的结果分析。本项目在考虑实用性的同时，更多的是模型构建的学习项目，从零开始对模型的训练过程进行拆分重构，并在原有基础上进行改进。本项目中可能涉及到学习过程的记录，可酌情参考。

## 当前本地演示

2026-12-14 完成[证据判断、旧例回放和全词表蒸馏对照](model/trainer/EVIDENCE_DECISIONS.md)。固定问题切换证据，再固定证据切换问法。学生在新题上改善，原工具任务仍有退化，保留 V4。可用[离线报告生成器](model/trainer/evidence_dashboard.py)查看配对样例和分项结果。

2026-12-14 完成[全失败组的 GRPO 与教师纠错对照](model/trainer/FAILED_GROUPS.md)。两种子均未获得稳定提升，演示继续使用工具 V4。报告含任务成功、配对恢复、调用成本和旧业务逐题回归。

2026-12-14 新增[多轮 GRPO 的三种奖励对照](model/trainer/CREDIT_ASSIGNMENT.md)与[离线对照页生成器](model/trainer/credit_dashboard.py)。基于同一起点和问题，按两个随机种子比较终态成败、整条轨迹评分和逐轮分配优势。公开统计可直接生成交互报告，无需模型权重。

2026-12-14 增加[多轮工具环境 GRPO 实验](model/trainer/AGENTIC_GRPO.md)。学生在线执行只读检索，训练时仅对自己生成的动作和回答计算策略损失。两组候选均保留为研究记录，演示继续使用工具 V4。

2026-12-14 完成[语义路由全词表蒸馏对照](model/distillation/semantics/RETENTION_KD.md)。固定同一学生起点和回放数据，对比普通微调、单教师保持和按任务选择双教师。分别检查未请求的请假提案、旧业务和连续填写。默认演示保留语义 V2。

2026-12-14 增加[申请进度与审批工作台](agent/APPROVAL_LIFECYCLE.md)。员工可按编号查看审批意见和下一步，主管与 HR 可从待办预览操作，确认时重新核对申请版本和环节。验证包括 622 项 Agent 工程检查和 14 项独立 MySQL 检查。文档列出了当前边界及下一阶段验收项。

2026-12-11 增加 [共享语义入口](agent/app/semantics/README.md)：普通对话与规划先结合近期对话、当前草稿及缺项，识别本轮动作、全部任务和字段。修复空请假请求后补充信息丢失、侧问清空草稿、检索任务掩盖请假义务的问题。
学生仍基于项目 Full SFT Qwen3-1.7B，语义 adapter 独立训练；普通工具 v4、资料规划 v2.1 与业务规划 v2 分工保留。程序控制真实工具、权限、状态机、确认与数据库终态。
扩量数据、教师改写、学生训练状态、连续对话与旧业务回归分别记录在 [语义学习实验](model/distillation/semantics/README.md)和[完整结果](model/distillation/semantics/RESULTS.md)。合成题分数不能代替实际多轮完成率。
当前保留 [语义学生 V2](model/releases/student-semantic-v2-20261211/README.md)；第三轮候选因旧能力和资料侧问退化未被采用。新表达原始模型为 730/767，修复后同题回放的终态与中间步骤成绩分开报告。
追加的[完整对话修复](agent/app/planning/RESULTS_FOLLOWUP_20261211.md)覆盖多任务遗漏、草稿追问误取消、占位假别、独立资料读取与长上下文超时；它是同一权重上的程序修复，历史评测成绩单独保留。

自主规划的 [当前使用方法](agent/app/planning/CURRENT_PLANNING.md)覆盖可执行依赖计划、结果驱动重规划、选择性失效、断点恢复、草稿修改和版本绑定确认。
网页勾选“自主规划”后输入目标，支持资料原文与本人请假流程；核对草稿并点击当前版本“确认提交”才会写库。
此前 M2 的同模型组合三组对照、调用成本、旧能力退化和失败记录见 [M2 历史验收](model/distillation/planning_v2/RESULTS.md)、[实验方法](model/distillation/planning_v2/README.md)及
[脱敏结果](model/distillation/planning_v2/results/summary.json)。权重只留在本机和训练服务器。

### API 对照配置

此前本机通过 OpenAI 兼容 API 使用 `glm-5.3`，用于对比模型能力对 Agent 可靠性的影响；保留 API 对照配置以便切回。
使用固定检索，不启用模型自主工具调用；请假与审批继续走确认后的业务工作流。
推理时，问题、对话上下文和检索到的资料片段会发送到配置的模型网关。
制度问答的生成内容未通过校验时，会明确展示可定位的检索原文片段供查阅；片段不冒充可靠总结，无检索证据时仍拒答。
部署配置见 `agent/config/local_demo.json`，`model_backend=external` 时启动器跳过本地权重加载，
核验 API 后启动网页。本机 `.env.local` 同步设置 `OPENAI_MODEL`、`RAG_LLM_MODEL`、
`RAG_MODEL_SIMPLE` 和 `RAG_MODEL_COMPLEX`，保持 `RAG_TOOL_CALLS=false`。
GLM-5.3 使用启用思考、低推理强度，并为思考与正文共用的输出预算预留空间。
本机设置 `LLM_TRUST_ENV=false` 以使用直接 HTTP 连接，TLS 证书验证保持开启。
密钥只存于被 Git 忽略的 `.env.local`，不会随代码提交。

原 V6 配置已备份在本机 `.qa/before-glm-api/`；恢复其中的 `env.local` 到 `agent/.env.local`、
`local_demo.json` 到 `agent/config/local_demo.json`，然后重启即可回退。
V6 权重仍在 `runs/trainpilot_agent_lora_v6/adapter/`，适配器 SHA256 为
`4d89275137bee224b724f06b2ff9990ab784d19e3ded9e570499b9abfd6407b8`。
权重和私有 `.env.local` 不随 Git 提交；历史 V7 实验和评测记录保留。

## 输出蒸馏试验

最新扩量版本采用**离线输出蒸馏＋校验过滤＋旧样本回放＋LoRA SFT**。
完整方法、复现前提、评测结果与已知退化见 [蒸馏实验记录](model/distillation/README.md)，
可提交的脱敏统计见 [第二轮实验摘要](model/distillation/results/round2_summary.json)。
本轮已固定为 [student-distill-r2-20261204](model/releases/student-distill-r2-20261204/README.md)，
后续工具学习在此固定 adapter 上另建实验，不覆盖原版。

首轮以 GLM-5.3 为教师，学生从原 Full SFT 底座与 V6 LoRA 接续训练。
数据构建、教师采样和过滤入口为 `model/distillation/output_data.py`；教师认证只在本机
读取被 Git 忽略的 `.env.local`，服务器只接收合成任务、教师最终输出与已校验权重。
不蒸馏教师思考文本，本轮也不训练自主工具调用。

```powershell
.\.venv-agent\Scripts\python.exe -m model.distillation.output_data build
.\.venv-agent\Scripts\python.exe -m model.distillation.output_data collect --workers 4
```

任务、参考答案与数据划分在教师调用前固定；教师输出仅通过校验后进入 SFT。
训练集混入原 V6 训练侧回放，完整新测试集和旧业务回归集不参与训练或挑选 epoch。
原始 Full SFT 断点可用 `python -m model.distillation.export_base` 流式导出为 BF16 分片，
保留来源 SHA256；这与原本 BF16 本地推理使用的底座精度一致，不合并 V6。

服务器使用独立环境、单张已核对的 GPU，执行：

```bash
TRAINPILOT_GPU_UUID=已核对的GPU_UUID bash model/distillation/run_remote.sh
```

配置位于 `model/config/distill_glm53_pilot.json`。入口先核验权重和数据哈希、监督目标未截断、
划分无交叉，再测原 V6，执行两次更新的试跑并恢复完成三轮训练。
通过新验证集选择 epoch，再对比完整新测试集和旧业务 JSON 回归集。
数据、断点、逐题输出和实验报告保存在 `runs/distill_glm53_pilot/`，不会自动替换网页模型。
这些指标只覆盖小规模合成任务与协议检查，不代表通用语义准确率或真实 Agent 总体成功率。
首轮评分复核入口为 `python -m model.distillation.audit_scores`：它保留原始逐题结果，
单独记录对等价时间表达的评分修正，不重训、不重新采样、不改变 epoch 选择。

第二轮扩量试验使用 `model/distillation/round2_data.py` 和 `batch_teacher.py`：
新合成场景、历史训练侧重新标注与旧训练回放分别记录来源，新增 100 条验证题和 200 条测试题，
第一轮已观察的测试题只作历史回归。批次格式失败可以单独重试，语义不符的教师答案不改写为参考答案。
配置为 `model/config/distill_glm53_round2.json`，从第一轮选出的 adapter 接续两轮；
`run_round2.sh` 对比原 V6、第一轮与第二轮，按新验证集及旧开发集保持情况选 epoch。
数据、逐题输出、训练断点和报告单独保存在 `runs/distill_glm53_round2/`。
数据审查发现部分合成编号含有场景名称，因此另用 `opaque_holdout.py` 创建一致替换编号的
验证/测试对照，以无语义编号验证集参与选模，并将无语义编号测试作为主要验收项。
原始数据与评分同时保留；两种编号版本是同一批题的配对变体，不计为额外独立测试题。

## 工具轨迹学习

从固定的第二轮学生另建 `tool_distill_v1`，让教师在合成环境真实执行 `search/read/list`，
记录动作与真实观察，校验后做 LoRA SFT，并用独立任务及旧能力回归验收。
方法、固定划分、预算和选模规则见 [工具学习实验](model/distillation/tool_learning/README.md)。
本轮不改变日常演示；模型权重仅保存在本机与训练服务器。
本轮已完成：同一套新工具合成测试从固定学生的 0/120 提升到 49/120，
但两跳、空结果恢复和分页仍未通过，历史业务回归也有退化，保留为研究候选。
结果见[工具学习验收](model/distillation/tool_learning/README.md#本轮验收结果)，
权重标识见[固定候选清单](model/releases/student-tool-distill-v2-20261204/README.md)。

## 可验证任务规划

后续按“任务规划与执行 → 真实环境评测 → 轨迹蒸馏／Agentic RL → 多智能体对照”推进。
研究路线与验收标准见 [RESEARCH_ROADMAP.md](RESEARCH_ROADMAP.md)。
第一阶段增加独立的 [M1 规划原型](agent/app/planning/README.md)，支持结构化依赖、真实只读工具、
草稿生成、有限重规划和检查点恢复。可单独指定 API 规划模型，不切换当前网页演示。
后续已加入自然语言和网页规划分支、训练学生模型，并完成 M2 的确认写入与受控对照；M1 历史验证与后续验收分别记录。
阶段性代码验证、模型实测和最终任务验收分别报告；程序化证据检查不视为通用语义准确率。

## 项目结构如下

```text
trainpilot/
├─ model/                   # 模型训练与评测
│  ├─ network/              # 自行实现的 Dense Transformer
│  ├─ config/               # 训练与模型配置
│  ├─ dataset/              # 数据处理与训练语料
│  ├─ trainer/              # 预训练、Full SFT、LoRA、GRPO
│  ├─ distillation/         # 教师标注、输出校验、选模与蒸馏实验记录
│  ├─ serving/              # 本机权重加载与工具兼容 API
│  └─ test/                 # 模型测试代码与历史测试日志
├─ agent/                   # Agent 搭建与本地演示
│  ├─ app/                  # LangGraph、业务服务、权限和 HTTP 接口
│  ├─ enterprise_rag/       # 企业语料、索引、检索与证据校验
│  ├─ local_runtime/        # 本地页面、服务编排与诊断
│  ├─ config/               # 当前本地演示的固定版本配置
│  ├─ sql/                  # 演示数据库结构及迁移
│  └─ tests/                # Agent 测试
├─ runs/                    # 原权重与实验路径保持不变（不提交）
├─ images/
├─ 启动项目.cmd
└─ 停止项目.cmd
```

重排后的命令（在仓库根目录执行）：

```bash
python -m agent
python -m model.trainer.train --config model/config/smoke.json
python -m model.trainer.train --config model/config/pretrain.json
python -m model.test.test_code.base_model_test --checkpoint runs/pre_train1-20261012/checkpoint.pt
python -m unittest discover -s model/test/test_code -p "test_*.py" -v
```

## 10.10

编写了RMSNorm与SwiGLU，这两个模块作为整个模型中最基本的操作模块是很重要的，两个模块的作用已经写到了layers.py中，这个文件主要描述的是层级的基本操作

## 10.11

编写了RoPE位置编码的代码，block，model的实现，并与lm_head组成成为完整的casualllm模板。上传了代码与结构图（保留）。

## 10.12

完成了epoch训练完整流程，下载了语料库并且在云服务器上进行部署与训练，预期今天将训练出最基础的语言模型，当前训练使用的是minimind提供的语料库，训练两个epoch后查看效果

## 10.13

检查当前基础模型的性能，进行直观测试和数值测试，测试结果已经保存到路径test_log\test_base_model_10.13,md，并且罗列接下来的工作路线

## 10.14

进行基础模型的数值分析收尾。现有的基础模型只具备文本续写的能力，在问答方面的表现会非常的奇怪，当前阶段进行的SFT是大模型有监督微调，目的是让大模型学会以回答的形式回答用户问题而不是进行续写，训练结束后对于不像询问的提问模型也会进行标准的回答。首先进行SFT的数据集预处理，主要需要包括数据重构，数据解码，数据选择，数据预处理(选择哪些数据计算损失，哪些数据不关注)

编写了SFT_dataset对象，读取sft数据之后，进行了比如随机去除思考标签，无sys时随机添加标签的操作，并且将读取的sft数据转变为正常的python可读取对象。训练的时候只考虑asst产生的回答，所以只对这部分的输出进行训练，增加合适的padding标签来避免他的损失进入训练过程。最后返回'input_ids','attention_mask','labels'，与训练器的输入保持一致。和续写模型相比由于数据集的变化考虑了更多情况。

添加了额外的数据检查，防止出现截断之后的数据泄露与无效数据，并且划分了数据集和验证集，将train函数新增了sft的入口，做好正式训练前的准备

## 10.15

使用基础Qwen模型作为基础模型，在Qwen1.5B-base模型上进行全量SFT训练，得到训练结果后进行测试，由于更换模型，需要替换一些对象返回组成与构成形式，前向生成使用的是官方的架构。这里换模型主要是为了测试官方的轻量小模型的性能是否相比于我们有明显的提升。

## 10.21

测评full sft qwen3模型，发现效果良好，与原本的自训小模型有本质的差别。一是数据集官方规范的更标准，二是qwen3-1.5b使用了28层block来进行训练和生成，能够理解并且处理更加复杂的任务，训练相关的数据已经进行了保存，训练时随着loss减少的速度变缓逐步的减小学习率，避免模型在优解附近震荡。接下来将进行工具调用与思考的lora训练，需要根据agent端产出的小demo运行完整的闭环。

## 10.30

基于Qwen3-1.7B完成企业业务LoRA SFT与V6修复训练，统一Agent提示词，通过状态对照、字段保留和固定证据RAG评测定位错误。发现旧业务修复不等于新表达泛化，进一步用多次采样区分“不能生成正确答案”和“能够答对但输出不稳定”。

从同一V6起点完成严格／分层奖励GRPO对照，两种奖励各运行两个seed、50次有效更新，以严格任务成功率、协议合法性和严重错误验收。分层奖励未稳定通过旧业务回归门槛，保留严格奖励和原V6，不以训练reward上涨判定改进。调试过程与结果见[测试记录](model/test/test_log/test_grpo_reward_ab_2026-10-30.md)。

