# student-semantic-v1-20261211

第一轮验证分数较高，但本机连续填写丢失字段，未通过实际对话验收。保留权重与失败记录用于后续对照。

本清单固定模型与 tokenizer 哈希，二进制文件仅在本机和授权服务器留存。共享语义协议需要 `SEMANTIC_ENABLED=true`，alias `trainpilot-goal` 加载对应 adapter；不能把它作为旧目标协议 adapter 直接使用。

方法、数据划分、失败及能力保持见 [完整实验记录](../../distillation/semantics/RESULTS.md)，哈希见 [manifest.json](manifest.json)。
