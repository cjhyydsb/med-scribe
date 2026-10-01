# LLM 双档制：开发档 35B-A3B，部署档 8B

病历字段抽取模型分两档：开发/验证档用 qwen3.6-35b-a3b（MoE 仅 ~3B 激活参数，79GB 内存开发机 CPU 可跑，用来确定抽取质量上限）；部署档用 Qwen3-8B（Q4 约 5GB，放进诊所机 8GB 显存）。两档统一走 Ollama 原生 API 的 JSON Schema structured output（OpenAI 兼容端点的 json_schema 支持不完整），抽取任务关闭 thinking 模式。部署档最终型号待真实问诊录音 A/B 实测后确定（备选 GLM-4-9B，无公开数据）。
