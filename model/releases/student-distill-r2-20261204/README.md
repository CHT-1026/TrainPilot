# 固定学生模型：student-distill-r2-20261204

此版本固定第二轮输出蒸馏所选的 `epoch_01 / step 526`。后续工具学习另建实验目录，不覆盖此版本。

- 架构：Qwen3-1.7B；项目 Full SFT 底座＋连续训练的 LoRA。
- adapter 权重 SHA256：`5140db7ab53734f233de94d63f1da457a6c2514252ff67323c1c41a2982e2f4a`。
- 主要无语义编号合成测试：195/200；旧业务 JSON：100/105；历史首轮测试：49/54。
- 相比首轮蒸馏，历史 54 题仍有 3 条新退化；本版没有自主工具学习验收，也未部署到日常网页。

权重附件位于 [同名 GitHub Release](https://github.com/CHT-1026/TrainPilot/releases/tag/student-distill-r2-20261204)。
附件含 adapter 和配套 tokenizer；[manifest.json](manifest.json) 固定附件、权重及底座分片哈希。
adapter 配置中的原机器绝对路径已改为相对路径，权重字节保持不变。

**附件不含项目 Full SFT 底座**。必须使用来源 checkpoint SHA256 为
`22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0`
的底座导出，不能用官方原始 Qwen 权重替代。

下载后先核对附件 SHA256，再解压；逐项核对 `adapter/` 文件与 manifest。
加载方法是显式加载匹配的底座，再执行 `PeftModel.from_pretrained(base, adapter_path)`。
本机固定副本在 `runs/frozen/student-distill-r2-20261204/adapter/`，原训练断点和优化器仍保留。

完整方法与局限见 [蒸馏记录](../../distillation/README.md)，
脱敏统计见 [实验摘要](../../distillation/results/round2_summary.json)。
