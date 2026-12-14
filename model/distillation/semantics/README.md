# 上下文语义入口实验

2026-12-14 追加[全词表蒸馏对照](RETENTION_KD.md)。下文记录此前训练，后续对照从已固定的 V2 出发，未改变本地默认配置。

这轮处理的是“用户到底要做什么”，不是重新训练检索器或更换业务状态机。普通对话与规划共用语义模型，输出对话动作、完整任务列表和用户字段；程序继续控制身份、权限、确认、工具参数及数据库写入。

基座仍为项目 Full SFT 的 Qwen3-1.7B。新训练仅更新独立语义 LoRA，普通 V4、资料规划 v2.1 和业务规划 v2 保留原权重。`trainpilot-goal` 在本轮部署中承载新语义协议，不能直接替换为旧目标解释协议使用。

数据是**公开虚构的合成业务对话**，不是实际员工记录。初始 6,400 条训练上下文、640 条验证上下文、1,280 条冻结验收上下文，覆盖 32 类场景。另有 256 条训练场景交给教师改写并重新解析，218 条通过与原合成标注的一致性检查，实际训练文件 6,618 行。训练集、验证集、验收集按场景组、表达库、日期、理由、申请编号和随机种子划分。

这些行并非等量的独立用户表达：原训练集有 2,700 种不同用户原话；上下文变体和模板相关性仍然存在。部分语义题给定的“已准备草稿”上下文不符合当前六类假别或工作日规则，不能拿来直接验收业务执行。数据审计和联合验收的确定性筛选规则均保留在结果中。

训练方法是**合成标注与教师改写复核的 SFT**，不是教师全词表 logits 蒸馏，也不是 RL。初始化使用上一轮 goal adapter；rank 16，6,430,720 个可训练参数，BF16 计算、FP32 adapter/AdamW、batch 8、学习率 3e-5、最多 800 次更新。按 640 条验证题选择 200/400/600/800 步检查点，冻结验收不参与选版。

服务器训练与验证：

```powershell
python -m model.distillation.semantics.data
python -m model.distillation.semantics.teacher augment
```

教师使用私有 `agent/.env.planner.local`。`TEACHER_APPROVED_HOST` 必须与用户授权的接口域名一致，密钥不进入数据或仓库。改写结果需先合并到训练配置中的 `data_path`，再上传公开合成数据与代码到授权训练环境。

```bash
python -m model.distillation.semantics.remote_train \
  --train-gpu <空闲且获授权的GPU-UUID> \
  --eval-gpu <另一张空闲且获授权的GPU-UUID>
```

入口会检查数据组与提示词重叠、编码截断、非空监督和 GPU 占用；不会停止其他作业。监督进程每个阶段导出 adapter，验证选版后才执行冻结验收。新实验必须改用新输出目录，不能覆盖这轮冻结文件。原始权重与 tokenizer 只保存在本机和授权服务器，仓库只保存代码、哈希、样例及汇总。

评测分开记录：

- 原始模型：对话动作、任务集合、全部字段、资料主题和年份范围的严格完整匹配；同时报告类别识别率、宏平均 F1 与误确认。
- 原 V4 普通入口：使用原提示词、原注入防护与来源路由，比较双方都能表达的“任务集合＋业务字段”。不把新旧 JSON 格式的差异算成能力收益。
- 约束后回放：仅在程序校验失败时允许一次模型修复，字段规范化只依据用户原文。保留原始模型成绩；这是同一批题上的回归，不是新的盲测。
- 模型与控制器联合验收：100 条固定选取的业务场景，真实模型、实际检索工具、实际业务服务和隔离 SQLite。它不是网页端到端成绩，也不验证真实检索质量、历史版本过滤或 MySQL 并发。
- 本机验收：真实网页接口、真实本地模型与现有资料，自动化只读、准备和取消草稿；核对业务表前后指纹。

第一轮实机连续填写仍出现字段重置，候选未通过真实对话验收。第二轮使用 `progressive_data.py` 实际运行生产请假、查询、确认节点：1,200 段训练对话产生 7,100 轮，去重后 5,382 个上下文；加入 2,560 条原训练回放及 218 条教师表达回放，得到 8,160 条训练记录。

第二轮另冻结 160 段验证对话（709 个去重状态）及 320 段全新验收对话（1,422 个去重状态）。全部确认只写入隔离 SQLite。新旧两组验证各固定取 256 条，按原始模型完整匹配的均值选择 100/200/400 步检查点；旧 1,280 题改作回归集。训练从第一轮固定 adapter 接续，学习率 1e-5、batch 8、执行 400 次更新。

`progressive_graph_eval.py` 还会在同样的 80 段新对话上对比两版模型：后续输入使用学生实际留下的图状态，不用标注修复状态。确认或取消前须先形成字段正确的草稿，最终核对隔离数据库。此面板禁用自由文本摘要模型和资料路径，覆盖普通请假业务图；本机另外验证真实 HTTP/SSE 和自主规划。

第三轮针对“委婉请求被当闲聊、假别补充污染原因”增加训练表达与学生访问状态。`dialogue_augmentation.py teacher` 只处理训练上下文，256 次教师改写中 234 次通过原标注复核；排除已有验证／验收表达及完整上下文重复后保留 114 条，不把重复表达算作新样本。

`dialogue_augmentation.py collect` 在 240 段训练对话上运行实际学生和业务图，采集 1,242 个可沿用原合成标注的状态，去重后 979 个。另有 178 轮的原标签与学生实际任务状态不相容，跳过而不强行修复状态。这是训练侧学生访问状态的监督扩充，尚不是完整的失败状态自动纠正闭环。

合并旧训练回放后为 8,283 个不同上下文。教师样本权重 4、学生访问样本权重 2，显式回放后训练文件为 9,604 行；加权重复不是额外独立数据。从固定 V2 接续，仍只训练语义 LoRA，最多 400 步，使用原两组各 256 条验证面板选版。

`dialogue_holdout.py` 在第三轮训练前冻结另外 160 段新表达对话，946 轮、767 个不同上下文、227 种用户原话。该面板与原生成器仍相关，不等于真实用户分布；后续原始单状态及实际状态连续对话都比较固定 V2 和新候选，模型选版不读取其成绩。以前查看过的题只作回归。

```bash
python -m model.distillation.semantics.dialogue_augmentation teacher
python -m model.distillation.semantics.dialogue_holdout
python -m model.distillation.semantics.dialogue_augmentation collect \
  --adapter runs/frozen/student-semantic-v2-20261211/adapter
python -m model.distillation.semantics.dialogue_augmentation assemble
python -m model.distillation.semantics.progressive_train \
  --run runs/semantic_v3_20261211 --skip-final-tests \
  --train-gpu <空闲且获授权的GPU-UUID> --eval-gpu <另一张空闲且获授权的GPU-UUID>
```

教师调用在配置了获准端点的本机执行；训练服务器只接收虚构数据、校验结果与源码。图采集／验收环境使用锁定 Agent 依赖和训练环境的 Torch，普通推理环境不要求安装 `datasets`。选择完成后，可分别使用 `evaluate --source .../expression_states.jsonl` 与 `progressive_graph_eval --source .../expression_holdout.jsonl --count 160` 运行原始和连续任务对照；均需传入 `--adapter` 与新的 `--output` 路径。首次失败、启动器重试、逐题输出和完整哈希保留在私有运行目录。

第三轮候选未通过旧能力和本机资料问答门槛，当前保留语义 V2。原连续对照和首轮程序恢复固定在提交 `4a4d5d21a63d8e36b0a4a57f89c56707649d4d45`；重现时在该提交的独立副本运行 `reproduce_graph_baseline`，其 `fixtures` 保存恢复前解释器与字段规范化源码。入口检查基础程序指纹，避免后续业务修复悄悄改变旧分数。`progressive_graph_eval` 使用所在提交的工作流，后续修复须另作开发回归，不能覆盖原始模型分数。详见 [历史保留版统计](results/retained_semantic_v2.json)。

详见 [RESULTS.md](RESULTS.md) 和 [最终部署版本说明](../../releases/student-semantic-v2-20261211/README.md)。
