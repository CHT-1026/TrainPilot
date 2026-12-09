# student-planning-20261209

研究演示版本：同一自有 Full SFT Qwen3-1.7B 底座，按任务使用通用规划和请假规划 adapter。
普通入口仍保留原工具 v4。新规划验证 28/30，新 60 题契约验收 46/60，完整旧能力保持门槛未通过。

[训练及验收记录](../../distillation/planning/RESULTS.md)；[模型清单](manifest.json)；
[网页与 CLI 用法](../../../agent/app/planning/CURRENT_PLANNING.md)。

权重只保存在本机和已授权训练服务器，未上传 GitHub Release。
模型输出规划 JSON，程序执行真实工具并校验；原生 Hermes 工具回放另行评测。
本机运行时的目标自修正与明确原文字段补齐属于程序能力，独立于冻结模型成绩。

