# 固定工具学习研究候选：student-tool-distill-v3-20261204

权重 SHA256：`2f27d0f8526cd7765afaed8fd303b2b542b0200d9f7073ed65d6c24062cca007`。
年份题审计修正后的 200 题对照：74/200 → 153/200。
其中 20 题在事后修正题面与索引后复测，180 题复用原记录；不是额外的新独立测试。

在 v2 上执行一次学生状态教师纠错、完整示范与旧训练回放，联合训练 LoRA 和四个工具 token。
选择 epoch 2；完整旧能力保持门槛通过：False。
此版本作为研究候选固定，没有替换演示模型。

**权重仅保存在本机和训练服务器。**
固定目录：`runs/frozen/student-tool-distill-v3-20261204/adapter/`。
使用原项目 Full SFT 底座和 peft==0.17.1；完整加载含工具 token 的 adapter 配置与参数。
[实验记录](../../distillation/tool_learning/TOOL_DISTILLATION_V3.md)。
