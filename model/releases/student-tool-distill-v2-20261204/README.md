# 固定工具学习研究候选：student-tool-distill-v2-20261204

权重 SHA256：`def79b948b3d1090f971e06157610b6fcb3d3e3b0c874725aeb9333114464687`。
来源：固定输出蒸馏学生 → 工具轨迹 LoRA → 四个工具 token 选择性修复 → 验证集选 epoch 01。

- 工具独立合成测试：0/120 → 49/120。
- 不启用裸 JSON 兼容；调用由模型提出、环境真实执行，检查最终事实与实际证据。
- 本阶段新增 8192 个 token 参数；旧 LoRA 与底座冻结。历史回归结果见[实验摘要](../../distillation/tool_learning/results/tool_distillation_summary.json)。
- 完整保持验收未通过：旧业务 100/105 → 98/105，历史问答 49/54 → 45/54。
- 这是研究候选，复杂任务仍需改善；尚未替换网页演示，也没有证明生产任务总体可靠性。

**权重仅保存在本机和训练服务器，不公开上传 GitHub。**
固定副本：`runs/frozen/student-tool-distill-v2-20261204/adapter/`。
使用项目锁定的 `peft==0.17.1` 加载完整 adapter（含四个 token 的参数和配置），
并配合原项目 Full SFT 底座；不能用官方原始 Qwen 权重替代。
底座来源和分片哈希沿用[原固定学生清单](../student-distill-r2-20261204/manifest.json)。

详细方法、失败分析和限制见[工具学习记录](../../distillation/tool_learning/README.md)。
