# student-semantic-v2-20261211

当前保留的语义学生，版本 `Student-Planning-v2.3-Dialogue`。项目 Full SFT Qwen3-1.7B 底座，rank 16、6,430,720 个可训练参数。从语义 V1 接续 400 步并选择第 400 步；第三轮新候选虽提高部分填写题成绩，但旧能力与本机资料侧问退化，因此未替换这版固定权重。

新表达原始模型完整匹配 730/767（95.18%），旧回归 1,139/1,280（88.98%）。原冻结连续业务图终态通过 125/160；之后加入明确请求／缺项的程序恢复，同题开发回放终态 160/160，全轮正确 122/160。回放不是新盲测，恢复不算模型训练收益。用户话语仍按冻结脚本顺序输入。

本机真实 HTTP／SSE 开发探针 17 轮、29 项通过；资料有可定位原文、侧问后草稿和确认版本保持，三张业务表前后指纹不变。没有向真实账户发送写入确认。尚未全面验收真实用户表达、多轮审批或生产并发。

模型和 tokenizer 仅在本机与授权训练服务器保存。[manifest.json](manifest.json) 固定文件哈希；公开仓库包含代码、合成训练样例与统计，不含二进制权重、密钥或真实员工会话。

当前配置为 [student_semantic_v2.json](../../../agent/config/profiles/student_semantic_v2.json)，本机 `SEMANTIC_ENABLED=true`、`SEMANTIC_MODEL=trainpilot-goal`。开启 <http://127.0.0.1:8081> 后新建对话。规划提交必须点击当前版本确认按钮。

完整方法与失败记录见 [实验报告](../../distillation/semantics/RESULTS.md)，汇总见 [retained_semantic_v2.json](../../distillation/semantics/results/retained_semantic_v2.json)。旧 M2 回滚须同时恢复旧 goal 权重并关闭新语义协议；只替换权重不能复现旧版行为。
