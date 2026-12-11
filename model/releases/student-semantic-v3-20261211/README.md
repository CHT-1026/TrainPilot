# student-semantic-v3-20261211

本轮在项目 Full SFT Qwen3-1.7B 上训练共享上下文语义 LoRA，普通对话和规划共用；工具 V4、资料规划 v2.1 及业务规划 v2 保留原权重。版本为 `Student-Planning-v2.4-Dialogue`，第三轮执行 400 步，由验证集选择第 200 步。

第三轮训练使用 8,283 个不同上下文，显式回放加权后为 9,604 行。新增训练材料包含 114 条复核去重的教师表达和 979 个学生实际访问状态；后者与旧数据存在重合，不能相加当成独立新增样本。没有使用教师 logits 或强化学习。

冻结新表达面板的原始模型完整匹配为 709/767；真实业务图连续对话终态通过 131/160。旧回归完整匹配 1037/1280。本机资料侧问未通过，且旧能力明显退化，候选不被采用；权重和失败记录保留，默认恢复语义 V2。这些成绩范围不同，不能合并为总体准确率。

模型和 tokenizer 只保存在本机及授权训练服务器。公开仓库仅包含 [哈希清单](manifest.json)、代码、配置模板、合成训练样例和 [实验结果](../../distillation/semantics/RESULTS.md)。

候选配置保留在 [试验 profile](../../../agent/config/profiles/student_semantic_v3.json)。当前演示以 `agent/config/local_demo.json` 为准，语义入口设置 `SEMANTIC_ENABLED=true`、`SEMANTIC_MODEL=trainpilot-goal`。版本切换后新建对话，打开 <http://127.0.0.1:8081>。规划确认仍绑定当前草稿按钮；旧源码／模型绑定的计划仅保留历史记录。

回退旧 M2 时，同时恢复 `student_planning_v2_1.json`、旧 goal adapter，并关闭 `SEMANTIC_ENABLED`。只替换权重而不切换协议不能复现旧版行为。审批多轮、复杂歧义、真实用户分布与生产并发尚未全面验收；不能把训练完成当作验收通过。
