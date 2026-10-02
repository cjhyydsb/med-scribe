# LLM 双档制：开发档 35B-A3B，部署档 8B

病历字段抽取模型分两档：开发/验证档用 qwen3.6-35b-a3b（MoE 仅 ~3B 激活参数，79GB 内存开发机 CPU 可跑，用来确定抽取质量上限）；部署档用 Qwen3-8B（Q4 约 5GB，放进诊所机 8GB 显存）。两档统一走 Ollama 原生 API 的 JSON Schema structured output（OpenAI 兼容端点的 json_schema 支持不完整），抽取任务关闭 thinking 模式。部署档最终型号待真实问诊录音 A/B 实测后确定（备选 GLM-4-9B，无公开数据）。

---

**附注（2026-10-02，真机跑批后修正）**：上文「抽取任务关闭 thinking 模式」与最终实现存在漂移，按真机实测修正决策——结构化抽取场景以**组合 A（请求不带 think 键）**运行：模型思考走响应 `message.thinking` 独立字段，format 的 grammar 约束保证 `content` 仍是严格符合 schema 的 JSON，思考文本不污染抽取输出（两档真机合计 77 次抽取零 JSON 解析失败、零 schema 违规）。不启用 `think=False`（该组合在部分 Ollama 版本会破坏 format），也不用 `/no_think` 软开关。实测数据与复核证据见 docs/research/bench-run-2026-10-02.md。
