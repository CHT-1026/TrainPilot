# 学生模型的目标解释与任务规划学习

本文保留前一轮学习记录；最新确认执行、恢复与三组对照见 [M2 验收](../planning_v2/RESULTS.md)。

本阶段使用项目自有 Full SFT Qwen3-1.7B 底座，接续工具 v4 的 LoRA，学习自然语言目标契约和依赖图计划。
推理时执行 `search/read/list`、本人申请查询、冲突检查及内存草稿，观察来自实际执行器。
不让模型在回答里模拟工具返回，也不使用教师输出代替学生的失败结果。

本轮结果见 [RESULTS.md](RESULTS.md)：新 60 题契约面板为 46/60；路由与单 adapter 同分，旧能力保持门槛未通过。
规划层使用项目约定的计划 JSON，与原生 Hermes 工具协议面板分开记录。

## 方法和训练来源

1. 提前固定 120 个训练、30 个验证和 40 个第一轮测试任务，包含十类检索／草稿／交互场景。
2. GLM-5.3 在公开虚构工具环境中生成目标解释和计划，执行后保留合规示范。有效采集阶段 256 次请求，接口报告 171,414 token；先前协议调试和 API 参考评测另记，不是完整账单。
3. 120 个教师任务产生 226 条筛选后的不同决策；27 条留作 CE 监控。第一阶段训练包含 1,194 条重复加权教师决策和 896 条旧训练回放，共 2,090 条，每个 epoch 262 次更新，训练两个 epoch。
4. 验证发现教师目标标签混入“本人申请”这一业务条件，学生会把它当成待检索的制度关键词。补训采用 136 条明确的合成用户目标契约和 104 条实际执行过的教师计划，各重复 6 次，加原 896 条回放，共 2,336 条，训练一轮、292 次更新。
5. 两阶段保留原 R2 学生作为冻结的旧业务 KL 参考；只在旧回放的 assistant 目标 token 上计算 KL。提示、工具观察、padding 和新规划标签不加旧能力 KL。

两阶段更新 LoRA 6,422,528 参数和四个选择性 token 的 8,192 参数，底座冻结。
第一阶段学习率 `1e-5`，第二阶段 `5e-6`；batch 4、梯度累积 2、max length 4096。
第一阶段 524 次更新、补训 292 次。所有监督目标通过完整前缀检查，没有截断；原始 adapter 保留并核对哈希。

这是输出／轨迹监督学习，加旧学生概率保持正则。后续补训的用户契约是程序标注，单独标明来源。
没有取得外部教师 logits，没有蒸馏隐藏推理，也没有完成环境 RL。
重复加权后的条数不是独立任务数；CE 监控与训练共享主题分布，只作损失监控，不作为独立能力成绩。

## 能力保持与任务 adapter 路由

直接接续训练会出现能力取舍，不能以新任务 loss 下降宣称旧能力全部保留。
通用规划和业务规划分别固定，另比较同一底座上的任务 adapter 路由；原工具 v4 保留为普通对话 adapter。
任务路由由目标类型触发，不调用远程教师，不把它描述为权重融合或单 adapter 的全面提升。
请假新目标多一次模型解释请求，需报告其成本，尚未做等总 token 成本消融。

路由方案在验证集上固定后另冻结 60 个验收任务：不同主题、2038 年日期、文档 ID 和新表达。
在同一新面板比较原 v4、单规划 adapter 和任务路由。旧 40 题结果保留，不能混合为一个总体准确率。
最终结果、逐类统计和保持情况写入本目录 `results/`，真实资料原文及原始运行轨迹不公开。

冻结模型面板使用单次目标解释。后续本机运行时的最多一次结构反馈重试、领域契约和明确字段补齐单独验证，
不回写模型成绩。模型或源码变化后开始新计划，保留旧检查点供复核。

## 复现入口

```powershell
.\.venv-agent\Scripts\python.exe -m model.distillation.planning.data
.\.venv-agent\Scripts\python.exe -m model.distillation.planning.teacher --env agent/.env.planner.local --workers 3
.\.venv-agent\Scripts\python.exe -m model.distillation.planning.assemble
```

训练服务器使用同一导出的自有底座和明确空闲 GPU，核验数据与权重后运行：

```bash
CUDA_VISIBLE_DEVICES=已核对的GPU_UUID .venv/bin/python -m model.trainer.qwen_lora_sft --config runs/planning_distill_v1/config.json
```

补训数据由 `python -m model.distillation.planning.repair` 构建，使用 `runs/planning_distill_v2/config.json`。
学生真实执行评测入口是 `model.distillation.planning.evaluate`；`--business-adapter` 明确启用任务路由对照。
`routing_holdout` 固定新验收集，`compare_routing` 先验证再测试。不得覆盖已经冻结或已经评测的输出目录。

网页入口、权限和已知限制见 [当前规划说明](../../../agent/app/planning/CURRENT_PLANNING.md)。

