# 从固定学生出发的真实工具轨迹蒸馏

实验：`tool_distill_v1`。日期：2026-12-04。此目录独立于日常演示，不修改网页模型或业务权限。

起点固定为 [student-distill-r2-20261204](../../releases/student-distill-r2-20261204/README.md)，
adapter SHA256 为 `5140db7ab53734f233de94d63f1da457a6c2514252ff67323c1c41a2982e2f4a`。
权重只在本机和训练服务器保存；公开仓库仅存代码、配置、哈希与脱敏记录。

## 方法与边界

本轮方法是**教师实际执行工具 → 校验完整轨迹 → 混入旧训练回放 → LoRA SFT**。
它仍是离线监督蒸馏，但监督对象扩展到连续动作及最终回答。
没有教师 logits/KL 蒸馏、环境 RL、学生状态纠错或权重融合；不监督教师隐藏思考。

教师只能看到与学生相同的系统协议、用户问题和执行器返回的观察。
参考答案、任务类别、训练划分和文档全集都不直接发送给教师。
每个 `tool` 消息均由环境实际执行所得，通过 call ID 关联请求；执行器不采用教师编造的工具返回。
保存时移除隐藏思考和调用前叙述，只保留结构化动作、实际观察和最终输出。
工具请求用 Qwen 原生聊天模板序列化，学生验收不启用裸 JSON 兼容调用。

环境是独立的虚构文档集合：`search` 做字词／编号匹配，`list` 提供目录，
`read` 每次最多返回两段并提供 `next_offset`。它用于训练可核验的操作流程，
不代表生产检索质量，也不覆盖真实生产权限或写操作。
事实回答采用原句摘录，评分核对完整事实句、年份、对象及实际交付证据；指标不是通用语义准确率。

教师采样复核发现 5 条验证答案的事实和引用正确，仅加了“开机前／关机前”标题而被严格逐字比较拒绝。
在学生训练和候选选模之前添加 `scoring.py`：只有标题紧邻对应完整事实句时才接受；标题与事实调换、
年份／否定／数值改变及额外结论仍失败。保留原始严格评分与独立审计记录，不重采样、不改写答案，
未查看任何学生测试输出。原始教师 534/540 通过，审计后 539/540；1 条非 JSON 输出仍失败。

## 固定任务与训练

教师采样前冻结 480 个训练、60 个验证、120 个测试任务。
10 类任务分别为：单次查询、关系两跳、旧码空结果恢复、正文分页、年份选择、
同日资料冲突、缺证判断、查询对象澄清、忽略资料内指令及无需工具的问候。
各划分使用不同问题表述，文档、设备编号及事实独立；编号由哈希生成，不含类别名称。
训练还混入上轮训练集中的 768 条样本，不从旧验证／测试题回放。

GLM 教师按当前本机已验证的配置调用：启用思考、低推理强度、温度 0、每次最多 4096 输出 token。
首次尝试关闭思考被接口以 HTTP 400 拒绝；仅重试这些未产生模型输出的任务，保留原始请求日志。
教师思考只在请求链需要时于内存回传，不作为训练目标或公开记录。
全程最多 3000 次请求、500 万接口报告 token；失败的语义答案不反复采样直到通过。

最终 SFT 只使用校验通过的教师轨迹。训练与验证先检查完整模板编码，
剔除超过 3584 token 的记录，为 4096 上下文预留 512 token 生成空间，不截断监督目标。
只监督 assistant 的工具调用、最终回答及结束符；工具观察和用户输入的标签为 `-100`。
结构化调用先序列化为字符串保存，编码时恢复，避免 Arrow 自动补齐空参数改变工具请求。
每条成功轨迹按 assistant 决策拆分成多个训练单元，使用 `supervise_last_assistant=true`
只监督当前一次输出。Qwen 模板会移除历史轮次的空思考前缀；逐步拆分后再严格核验当前
训练前缀等于推理生成前缀，避免把仅在历史位置出现的工具调用误当成当前生成示范。

配置见 [tool_distill_v1.json](../../config/tool_distill_v1.json)：
保留原 LoRA 结构（r=16、alpha=32、q/k/v/o），学习率 1e-5、3 epoch、batch 2、累积 4、
BF16 计算、FP32 冻结底座／可训练 adapter、梯度检查点、seed 20261206。
先跑两次更新验证，再从本轮优化器断点续训。

## 选择与验收

选模规则先固定：工具验证集成功数优先，旧 70 题开发集不得丢失固定起点已经答对的题，
同分时比较旧开发集成功数，再选较早 epoch。所有验证题均评测，不按教师成败筛掉难题。
若没有候选通过保持门槛，仍评测验证集最优候选以诊断，但不将其认定为可替换版本。

选定之后才运行新 120 题工具测试，同时测固定起点，报告逐题新增成功与退化。
另测历史业务 105 题、首轮历史 54 题和上轮无语义编号 200 题，分别报告，不能混为总体准确率。
工具测试核对真实执行、最终事实与证据，保留原始输出、错误类型、调用次数和截断情况。
只有一个 seed、环境种类和表述覆盖有限；真实 LangGraph 多轮业务仍需另外验收。

## 执行与产物

### 四个工具 token 的选择性修复（tool_distill_v2）

第一阶段的原生工具验证仍为 6/60。参数检查发现固定 BF16 底座的
`<tool_call>`、`</tool_call>`、`<tool_response>`、`</tool_response>` 四行完全相同，
而输入嵌入与输出头共享权重。只训练 q/k/v/o LoRA 无法使这些相同输出行得到不同分数；
贪心解码因此不能可靠区分工具开闭标记。原始 tokenizer 的往返测试保留工具标签，
所以“解码删标记”这一早期猜测已被排除；FP32/BF16 对照也未消除首 token 失败。

修复依据协议试跑、验证和底座参数检查决定，未依据工具测试结果设计。
从第一阶段通过旧开发集保持门槛的 epoch 01 接续，使用 PEFT `trainable_token_indices`
只为四行增加 8192 个可训练参数。初始化时逐项核对旧 LoRA 权重不变；本阶段冻结 LoRA 和底座，
只学习这些 token 的输入／共享输出表示。单元测试验证：无选中 token 的输入也能通过共享输出头
产生梯度、其他参数不变、保存重载后输出一致。

配置见 [tool_distill_v2.json](../../config/tool_distill_v2.json)：同一批教师数据和回放，
学习率 1e-4、weight decay 0、2 epoch、其余批次／上下文设置相同，seed 20261207。
训练数据没有新增教师调用或测试题回放。选模继续要求旧 70 题开发集无新增退化，
先按完整 60 题工具验证选择，再运行独立测试及历史回归。它仍是监督蒸馏，不是 RL。

在已完成第一阶段选模和准备冻结资产后执行：

```bash
TRAINPILOT_GPU_UUID=已核对的空闲GPU_UUID bash model/distillation/tool_learning/run_v2.sh
```

本阶段保存在 `runs/tool_distill_v2/`；`token_initialization.json` 固定来源和选择性参数范围。
新增 token 行使用标准 PEFT adapter 存储，底座文件与原固定学生副本不被改写。

```powershell
# 本机：教师凭据只从被忽略的 agent/.env.local 读取。
.\.venv-agent\Scripts\python.exe -m model.distillation.tool_learning.data
.\.venv-agent\Scripts\python.exe -m model.distillation.tool_learning.teacher --smoke-per-family 2 --workers 2
.\.venv-agent\Scripts\python.exe -m model.distillation.tool_learning.teacher --workers 4
# 复核保存的执行结果，不调用模型；随后重新导出逐步训练数据。
.\.venv-agent\Scripts\python.exe -m model.distillation.tool_learning.audit
.\.venv-agent\Scripts\python.exe -m model.distillation.tool_learning.teacher --workers 4
```

```bash
# 训练服务器：同步代码、固定底座／adapter 和冻结数据，不同步教师密钥。
.venv/bin/python -m pip install -r model/distillation/tool_learning/requirements.txt
TRAINPILOT_TEST_TOKENIZER_DIR=runs/distill_fullsft_base .venv/bin/python -m unittest model.test.test_code.test_tool_distillation -q
# 数据完整、摘要和 SHA256 检查后创建就绪标志。
touch runs/tool_distill_v1/data/TEACHER_READY
TRAINPILOT_GPU_UUID=已核对的空闲GPU_UUID bash model/distillation/tool_learning/run.sh
```

`runs/tool_distill_v1/` 保存固定任务、教师执行日志、训练数据、输入核验、
所有训练断点、按 epoch 的真实执行验收、选择理由与最终逐题报告。
固定起点另外保存在 `runs/frozen/student-distill-r2-20261204/adapter/`，不被本轮训练覆盖。
复现旧能力对照还需要上轮冻结的开发／回归／无语义编号题及对应报告，单独克隆代码不包含这些资产。
