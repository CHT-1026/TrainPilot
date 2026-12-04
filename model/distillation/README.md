# TrainPilot 输出蒸馏实验记录

记录日期：2026-12-04。实验标识：`distill_glm53_round2`。
代码基线为 `v1.0 / 4ab8488`；本记录及蒸馏代码是该基线之后的工作区改动，不属于原 v1.0 已有结果。

## 1. 使用了什么方法

本轮采用**基于教师最终输出的离线序列级蒸馏（response / sequence-level distillation），通过 LoRA SFT 实现**。
完整流程是：

1. 预先构造任务、参考答案及训练／验证／测试划分。
2. 调用教师 `glm-5.3`，取得各任务的最终 JSON 或带引用回答。
3. 用确定性协议与证据检查筛选教师输出，保留合格示范。
4. 与旧训练样本回放合并，按完整提示去重。
5. 从上一轮选出的学生 LoRA 接续监督微调，训练新的 LoRA 参数。
6. 用验证集选 epoch，再对固定测试及历史回归做比较。

这里“蒸馏”描述监督数据来自教师，“SFT”描述训练目标，“LoRA”描述参数更新方式。
教师只能通过 API 访问，学生没有读取教师权重、隐藏层或 token 概率分布。
因此，本轮没有实现 logits/KL 蒸馏、on-policy KD、DPO 或 GRPO；也没有使用环境奖励更新学生。
多轮任务以“已有对话与状态 → 当前轮最终输出”的形式训练，没有进行连续工具交互的轨迹蒸馏。

教师请求启用了思考、推理强度为 `low`，**训练样本仅保存最终回答，不保存或监督教师的 `reasoning_content`**。
本轮属于现有预训练模型的后训练，不是重新预训练。

### 训练目标

对教师示范和回放样本统一使用下一 token 交叉熵：

```text
L = - sum(log p_student(y_t | prompt, y_<t)) / 有效 assistant token 数
```

提示词和 padding 的标签为 `-100`，只监督 assistant 正文与结束标记。
梯度累积按有效监督 token 数加权。筛选函数只决定哪些示范进入训练，不是本轮的 RL reward。
实现见 [QwenSFTEncoder](../dataset/dataset.py)、[SFT 损失](../trainer/SFTtrain.py)、
[训练循环](../trainer/trainer.py)和 [LoRA 入口](../trainer/qwen_lora_sft.py)。

## 2. 教师、学生和权重沿革

| 项目 | 本轮实际使用 |
|---|---|
| 教师 | 已接通的 OpenAI 兼容接口中的 `glm-5.3` 模型名 |
| 学生架构 | Qwen3-1.7B，底座独立参数数为 1,720,574,976 |
| 实际底座 | 项目已有 Full SFT checkpoint 的 BF16 导出副本 |
| 初始 LoRA | 首轮蒸馏选出的 `epoch_02/adapter` |
| 可训练参数 | 6,422,528，仅更新 LoRA，底座冻结 |
| 本轮候选 | 训练两轮后按验证规则选择 `epoch_01/adapter` |
| 日常演示 | 继续使用 GLM；本轮学生权重未自动部署 |

沿革为：`项目 Full SFT 底座 + 原 V6 LoRA → 首轮输出蒸馏 → 本轮扩量接续 SFT`。
该学生使用 Qwen 架构及项目训练权重，不应与仓库自行实现的 Dense Transformer 基础训练路线混为一谈。
LoRA 是在同一底座上接续更新，不是把 GLM 权重合并到学生中。

关键文件的 SHA256：

| 文件／阶段 | SHA256 |
|---|---|
| 原 Full SFT checkpoint | `22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0` |
| 原 V6 adapter | `4d89275137bee224b724f06b2ff9990ab784d19e3ded9e570499b9abfd6407b8` |
| 本轮起点：首轮 epoch 2 adapter | `ed44b9f740a312692c2bdc46d0220a4418d1395ef98524c6ca891b6de1db0de8` |
| 本轮选中：epoch 1 adapter | `5140db7ab53734f233de94d63f1da457a6c2514252ff67323c1c41a2982e2f4a` |

BF16 副本由完整源 checkpoint 在本机流式导出，再校验并传到训练机器；不含优化器，也不预先合并 LoRA。
训练入口随后以 FP32 参数加载，使用 BF16 autocast 计算。评测使用 BF16 底座和 FP32 adapter。
本轮没有使用 4-bit 量化或 QLoRA。官方原始 Qwen 权重不能直接替代项目 Full SFT 底座复现本结果。

## 3. 数据规模与教师采样

| 数据环节 | 数量 |
|---|---:|
| 新合成候选任务 | 1,917 |
| 历史 V5 训练侧重新标注候选 | 1,500 |
| 教师待标注任务合计 | 3,417 |
| 通过校验的新合成教师示范 | 1,768 |
| 通过校验的历史重新标注 | 1,372 |
| 合格教师标注合计 | 3,140 |
| 合并去重后保留的旧样本回放 | 1,064 |
| 最终独立训练提示数 | **4,204** |

历史重新标注不是全新问题；同一样本跨 epoch 再训练也不计作新样本。
训练覆盖 30 类业务场景、90 种训练表达模板及 10 类固定证据问答；参数变体不等于新增模板。
最终任务模式为：意图／字段 3,388 条、企业结构化 RAG 482 条、OA 引用问答 274 条、直接回答 42 条、Agent 回答 18 条。

教师采样采用最终答案批量标注，通常每批 8 条、并发 6；先以并发 2 做 6 批试采样。
对批次格式失败项改用每批 4 条、并发 4 重试。仅包裹整个批次的 JSON 代码围栏可被去除，
JSON 对象可规范化序列化；没有把语义不符的答案手工改成参考答案。

请求参数为 `temperature=0`、`thinking.type=enabled`、`reasoning_effort=low`、`max_tokens=4096`。
本次共记录 **474 次请求、2,875,847 个 API 返回的总 tokens**；这不是独立核对的账单金额。
最终仍有 12 条采样／批次格式错误，连同其他未通过检查的输出均未进入教师示范集。
批量请求中的样本 ID 也包含任务元信息，教师并非盲测；这些 ID 不作为学生的消息输入。

### 校验与数据隔离

- 意图输出必须是单个 JSON，对顶层字段、意图、完整已知字段和枚举做精确检查。
- 证据问答检查事实文本、对象、年份、否定词及引用位置；企业问答检查 `refused/claims/sources` 契约。
- 任务参考答案由场景代码预先给定，教师输出与其核对；没有逐条完成人工语义审核。
- 候选任务、原始划分和过滤器在教师采样前固定；验证／测试不送入本轮教师标注或 SFT 训练。
- 回放只取旧训练侧数据；完整提示重复时优先保留本轮合格教师输出。
- 检查覆盖既定 group 和完整提示的精确交叉，不等于完成全量语义近重复排查。
- 实际最长训练样本为 1,543 tokens，验证样本为 1,203 tokens，均完整保留目标答案。

## 4. 训练配置

完整配置见 [distill_glm53_round2.json](../config/distill_glm53_round2.json)。

| 参数 | 值 |
|---|---|
| epochs | 2 |
| micro batch / 梯度累积 | 4 / 2，常规有效 batch 为 8 |
| 最大序列长度 | 2,048 |
| 学习率 / weight decay | `1e-5` / `0.01` |
| optimizer / gradient clip | AdamW / `1.0` |
| 随机种子 | `20261205`，该数值是种子，不是实验日期 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| LoRA 目标层 | `q_proj`、`k_proj`、`v_proj`、`o_proj` |
| 计算与内存 | BF16 autocast、梯度检查点开启 |
| 更新数 | 共 1,052 次；两步试跑包含在其中，不额外累计 |
| 选中快照 | epoch 1，global step 526 |

本轮从上一轮 adapter 建立新优化器；仅在本轮两步试跑后恢复本轮断点。
运行环境为 Linux、Python 3.12、PyTorch `2.6.0+cu124`，单张驱动报告 48 GiB 显存的 RTX 4090。
依赖入口为 [requirements-server.txt](requirements-server.txt)，完整实际依赖保存在本机运行目录的 `environment-lock.txt`。
续训进程的训练循环计时约 1,388.5 秒，包含其 epoch 验证与导出，不包含该进程的模型／数据初始化、教师采样、两步试跑和全部能力评测。
其 PyTorch 峰值已分配显存约 22,984 MiB；这与 `nvidia-smi` 的缓存／上下文等总占用不是同一统计口径。

## 5. 选模与评测

新验证集 100 条，新测试集 200 条；另有 70 条旧开发题参与保持能力的选模检查。
历史 54 题和旧业务 JSON 105 题此前已经观察过，只作为回归面板，不能称为新增盲测。

训练过程中审查发现：部分合成业务／设备编号包含场景名称，可能给模型额外提示。
因此在候选 epoch 评测、选择及最终测试前，追加一致替换为无语义编号的验证／测试版本。
该检查不是一开始预注册的额外基准；**训练数据保持原样，训练中的编号提示问题尚未被清除**。
原始和无语义编号版本是同一批题的配对变体，不应合计成 400 条独立测试题。
实现和映射清单见 [opaque_holdout.py](opaque_holdout.py) 及本机 `data/opaque_manifest.json`。

选模优先满足：旧开发集中上一轮答对的题没有新增失败，且无语义编号验证分数不下降。
随后比较无语义编号验证通过率与旧开发通过率之和；同分取更早 epoch。
两个 epoch 的该选模分数相同，均为 `94/100 + 69/70`，因此选择 epoch 1。
所有测试题均未用于选择 epoch；训练 loss 没有作为唯一选模依据。

三种学生均使用相同底座、聊天模板、greedy 解码及 512 个新 token 上限评测。

| 面板 | 原 V6 | 首轮蒸馏（220 条） | 本轮（4,204 条） |
|---|---:|---:|---:|
| **主要新测试：无语义编号** | 151/200 | 158/200 | **195/200** |
| 原始编号新测试 | 147/200 | 156/200 | 199/200 |
| 旧业务 JSON 回归 | 83/105 | 92/105 | 100/105 |
| 历史小面板 | 36/54 | 51/54 | 49/54 |

这些分数是合成任务上的精确协议与受限事实／引用检查，不是企业语义准确率、检索召回率或真实 Agent 总体成功率。
事实检查仍可能拒绝某些有效改写。历史小面板沿用首轮已记录的时间表达评分修正，不能与首轮原始未修正统计混用。

### 已确认的保持能力缺口

相对首轮蒸馏，历史 54 题中有 **3 条原本答对、现在答错**，同时修复 1 条原有失败，净减少 2 条：

| 样例标识 | 退化表现 |
|---|---|
| `distill/test/short_leave/template-1/1` | 明确请假目标被误判为 `clarify` |
| `distill/test/fill_dates/template-0/0` | 已给日期又被填入 `reason` |
| `distill/test/fill_dates/template-0/1` | 已给日期又被填入 `reason` |

旧业务 JSON 105 题相对首轮没有新增失败，并新增答对 8 条；这不能抵消另一面板的回归。
相对原 V6，这两块历史面板没有新增失败，但不能据此声称相对所有历史版本都全面保持。
本轮未自动部署，日常网页继续使用现有 GLM 配置。

## 6. 复现入口与必要资产

下面是干净工作副本的流程说明，不应在已有结果目录上当作全新实验直接执行。
构建器会拒绝重复冻结；训练入口会检查断点／数据签名，运行脚本会复用已有评测结果。
精确核对本次结果需要冻结数据、原始教师记录、匹配的起点权重、运行环境及快照。
重新调用同名 API，即使温度为 0，也不能保证获得相同输出或相同文件哈希。

必须具备的本机／训练机相对路径：

| 路径 | 用途 |
|---|---|
| `runs/qwen-fullsft/checkpoint.pt` | 仅在需要导出时使用的完整原始 Full SFT 断点 |
| `runs/qwen-base-reference/` | 配置、词表与聊天模板 |
| `runs/distill_fullsft_base/` | 已核验的 BF16 底座分片与导出清单 |
| `runs/trainpilot_agent_lora_v6/adapter/` | 原 V6 对照 |
| `runs/distill_glm53_pilot/data/` | 首轮冻结数据及历史面板来源 |
| `runs/distill_glm53_pilot/student/epoch_02/adapter/` | 本轮固定起点 |
| `model/dataset/datasets/trainpilot_agent/v5/`、`v6/` | 历史训练／开发数据来源 |

教师采样在本机进行，沿用私有 `agent/.env.local` 的接口地址、密钥和 `OPENAI_MODEL=glm-5.3`。
接口连接信息和 SSH 配置不属于可提交实验记录。训练服务器接收冻结数据和模型资产，不需要教师密钥。

```powershell
# 本机 Agent 环境：构造、试采样、完整标注、重试批次错误、建立编号对照。
.\.venv-agent\Scripts\python.exe -m model.distillation.round2_data
.\.venv-agent\Scripts\python.exe -m model.distillation.batch_teacher --workers 2 --limit-batches 6
.\.venv-agent\Scripts\python.exe -m model.distillation.batch_teacher --workers 6
.\.venv-agent\Scripts\python.exe -m model.distillation.batch_teacher --workers 4 --batch-size 4 --retry-batch-errors
.\.venv-agent\Scripts\python.exe -m model.distillation.opaque_holdout
```

```bash
# 训练机：准备独立环境，并将上述冻结数据和匹配资产放到相同相对目录。
python3 -m venv .venv
.venv/bin/python -m pip install -r model/distillation/requirements-server.txt
.venv/bin/python -m model.distillation.round2_control check
touch runs/distill_glm53_round2/data/TEACHER_READY
TRAINPILOT_GPU_UUID=已核对空闲的GPU_UUID bash model/distillation/run_round2.sh
```

脚本要求启动时空闲显存至少 40,000 MiB，这是当前配置的保守准入门槛，不是 LoRA 的理论最小显存。
如果缺少 BF16 底座，在拥有完整原始 checkpoint 的机器运行 `python -m model.distillation.export_base` 再传输；不要对缺失／不完整断点执行导出。
本轮入口固定校验首轮起点 SHA。用新数据重训首轮后，应将不同权重作为新实验显式更新配置与校验，不能静默替换本次起点。

## 7. 仓库记录与本机产物

可提交的统计与指纹见 [results/round2_summary.json](results/round2_summary.json)。
原始证据保存在本机 `runs/distill_glm53_round2/`：

- `data/manifest.json`、`teacher_summary.json`、`teacher_outputs.jsonl`、`teacher_batches.jsonl`；
- `data/train.jsonl`、验证／测试及无语义编号配对文件；
- `student/run_manifest.json`、`metrics.jsonl`、断点与各 epoch adapter；
- `evaluation/selection.json`、三个模型的逐题输出、`experiment_report.json`；
- `experiment_manifest.json`、`input_verification.json`、环境锁定清单与日志。

`runs/` 被 Git 忽略，因此单独推送代码／本文不会自动附带数据和权重，也不能视为已发布完整可复现实验包。
本次提交范围是说明、脱敏统计、训练配置、蒸馏源码和相应测试；密钥、SSH 文件、内部服务地址、
私有资料及原始运行产物维持本机管理。

2026-12-04 按项目所有者要求固定模型为
[student-distill-r2-20261204](../releases/student-distill-r2-20261204/README.md)。
仓库保存版本清单；按项目所有者决定，adapter／tokenizer 附件仅保存在本机与训练服务器，不公开发布。
本地附件经过路径脱敏，权重字节不变。
附件不含项目 Full SFT 底座，清单固定底座来源及全部导出分片 SHA256。
`python -m model.distillation.freeze_release` 可从本机原始产物重建固定副本与附件。

## 8. 结论与下一步

本轮扩量接续训练在该合成新测试上取得提升，仍存在历史任务退化。
只有一个训练 seed，数据量、训练步数与学习率等也同时变化，不能把收益单独归因于样本数，或声称已经达到教师的通用能力。
尚未验证新的自主工具执行能力、STEM/Coding 能力及真实 LangGraph 多轮业务验收。

下一轮优先处理日期／原因的字段绑定、短句请假的意图保持、训练编号去场景提示，并用真实失败会话做纠错与保持能力验收。
