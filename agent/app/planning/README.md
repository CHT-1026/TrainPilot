# M1：可验证的任务规划原型

本文保留 M1 独立 CLI 阶段的设计与历史结果。后续自然语言目标、网页接入和学生规划学习见
[当前规划入口](CURRENT_PLANNING.md)，不把 M1 的 API 参考结果当作学生模型能力。

研究路线见 [RESEARCH_ROADMAP.md](../../../RESEARCH_ROADMAP.md)。本入口独立于现有网页／业务图，
实现真实索引／ACL、请假数据访问与草稿校验的适配；默认使用公开夹具与隔离 SQLite。
本阶段只读、准备草稿，不提交申请。
目标契约由调用者给定，模型只生成剩余计划，控制器负责依赖校验、执行、验收和有限重规划。

本轮实现与开发验证结果见 [RESULTS_M1.md](RESULTS_M1.md)：25 项相关测试通过，公开夹具及获准真实后端均完成了程序契约检查。
当前是可信本机操作者使用的 CLI，不把用户名参数视为 HTTP 认证。

## 已实现的执行语义

- `evidence_lookup`：search/list 发现文档，read 取得原文，检查指定字面条件及不同文档数。
- `leave_preparation`：上述证据＋查询自己的申请＋全量有效申请的日期冲突检查＋草稿。
- 步骤有唯一 ID、工具参数和依赖；参数支持 `{"$input":"字段"}`、`{"$ref":"步骤.hits.0.doc_id"}`。
- 拒绝未知工具、身份覆盖、伪造完成状态、循环依赖、无依赖引用和未经发现的文档读取。
- 准备草稿前重新检查日期冲突及证据可访问性；模型不能修改用户指定的日期、类型和原因。
- 计划不限定唯一顺序。程序只在证据／产物检查通过时结束，未执行的额外步骤会跳过。
- 空结果、执行失败和不合法计划会在全局预算内重规划；权限／证据变化和不可重试错误停止执行。
- 缺字段或日期冲突暂停等待用户；补充输入使旧产物失效、草稿版本递增，预算不会重置。
- 每一步前后原子保存私有 JSON 检查点，并使用操作系统文件锁限制同一 run 的并发执行。
  中断后只重做尚未记录完成的只读操作，成功步骤不重做。调用次数包含已计费的中断尝试。
- 检查点记录源码摘要、规划器身份、采样参数和预算；不允许悄悄切换模型、后端或源码续跑。

## 本地运行

在仓库根目录执行。无需 GPU 或数据库的离线控制：

```powershell
.\.venv-agent\Scripts\python.exe -m agent.planning --goal agent/planning_examples/leave_preparation.json --scripted-plan agent/planning_examples/plans/leave_control.json --backend sandbox --runs-dir runs/planning_m1/offline_leave
.\.venv-agent\Scripts\python.exe -m agent.planning --goal agent/planning_examples/evidence_lookup.json --scripted-plan agent/planning_examples/plans/empty_recovery_control.json --backend sandbox --runs-dir runs/planning_m1/offline_recovery
```

`scripted_control` 是预先给定计划的执行器控制实验，不是模型规划能力成绩。
Sandbox 使用真实 corpus 工具和业务规则，SQL 仅由隔离 SQLite 适配；不验证 MySQL 原生锁、事务并发或 HTTP 认证。

API 规划可选私有配置 `agent/.env.planner.local`，包含 `OPENAI_API_BASE`、`OPENAI_API_KEY`、
`OPENAI_MODEL` 和 `OPENAI_ENABLE_THINKING`。该文件由 Git 忽略；数据库仍从现有 `agent/.env.local` 加载。
也可用 `--llm-env` 指向已有私有 API 配置，而不切换当前网页模型。

```powershell
.\.venv-agent\Scripts\python.exe -m agent.planning --goal agent/planning_examples/leave_preparation.json --backend sandbox --llm-env agent/.env.planner.local --runs-dir runs/planning_m1/api_fixture
```

`sandbox` 的目标文件应为公开合成内容。真实数据进入 API 规划之前，需要用户明确授权接收主机。
本项目用户已于 2026-12-09 授权使用现有配置的网关验证真实资料与演示账号摘要；运行时仍要显式限定主机：

```powershell
.\.venv-agent\Scripts\python.exe -m agent.planning --goal agent/planning_examples/leave_preparation.json --backend real --user employee_zhao --llm-env agent/.env.planner.local --private-data-host 已授权API主机名 --runs-dir runs/planning_m1/real_leave
```

此模式需要当前 MySQL／资料索引就绪。未提供主机授权或配置主机不匹配时拒绝执行；授权摘要绑定检查点。
发送内容包括目标、必要工具观察和申请摘要。规划上下文中的申请列表只保留编号、类型、日期和状态。
真实原文和记录仅保存在忽略目录，公开汇总只保留任务状态、调用与成本统计。
真实用户角色从现有用户库取得，不接受模型生成的角色。
`search` 上限 3 条、`read` 上限 2 段，防止把原始大批工具结果直接塞进规划上下文。
默认每个任务最多 16 次工具尝试、5 次规划请求、3 次重规划、180 秒活跃时间、30000 个接口报告 token。
实际可用规划请求数还受“初次＋重规划次数”约束；API 账单与接口 token 统计不等价。
活跃时间包含返回的调用耗时，中断进程未返回的耗时可能不完整；持久化的请求／工具次数仍限制重放。

终端输出 `run_id` 和检查点路径。恢复：

```powershell
.\.venv-agent\Scripts\python.exe -m agent.planning --resume 实际run_id --backend sandbox --llm-env agent/.env.planner.local --runs-dir runs/planning_m1/api_fixture
```

需要用户补充信息时，可额外传 `--inputs 路径.json`，文件只允许 leave_type/start_date/end_date/reason。
源码或模型变化后开始新 run，保留原检查点；M2 再设计生产迁移和跨会话集成。
示例日期需按实际使用日期更新；当前示例为 2030 年，程序不会替用户推断或改写日期。

## 验收与边界

```powershell
.\.venv-agent\Scripts\python.exe -X utf8 -m unittest agent.tests.test_planning -v
```

检查点的 `completed` 表示本任务的程序化契约通过，**不等于语义正确、制度适用性或生产可用性通过**。
字面条件无法识别所有错误对象、否定和过期政策；M3 需建立独立语义／终态验收集。
运行轨迹可以用于后续过程诊断和训练数据构建，本里程碑没有训练模型，也没有环境 RL。
检查点包含原文与业务记录，只保存在忽略目录；不要将原始文件上传公开仓库。
