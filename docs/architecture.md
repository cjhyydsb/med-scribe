# 架构草案（Draft）

> 状态：草案，需求经 `/to-spec` 细化后修订。每个"待定决策"确定后写成 `docs/adr/` 下的 ADR。

## 总体形态

Web 应用（前端单页 + 后端 API），核心是一条处理管线：

```
录音 → ASR 转写（含说话人分离）→ LLM 结构化抽取 → 模板渲染 → 医生审核 → 导出
```

## 模块划分

| 模块 | 职责 | 候选方案（待定） |
| --- | --- | --- |
| 录音/上传 | 浏览器 MediaRecorder 录音、音频文件上传 | — |
| ASR | 语音转文字 + 说话人分离 | 本地 Whisper（faster-whisper）；云服务：讯飞、阿里云、腾讯云 |
| 结构化抽取 | 从转写文本抽取病历字段，输出受 JSON Schema 约束 | LLM（GLM / GPT 等）+ function calling / structured output |
| 模板引擎 | 科室/病种模板定义与病历渲染 | 模板 = JSON Schema + 占位符模板（Handlebars / Jinja 风格） |
| 审核/编辑 | 病历初稿的富文本/表单编辑 | — |
| 存储 | 音频、转写、病历、模板 | PostgreSQL + 对象存储（音频） |

## 核心数据模型（初步）

- **Consultation（问诊）**：一次问诊会话，关联音频、转写、病历
- **Transcript（转写）**：带说话人标签的分段文本（医生/患者/其他）
- **NoteTemplate（病历模板）**：科室/病种维度，字段 Schema + 渲染模板
- **MedicalRecord（病历）**：按模板生成的结构化病历 + 医生修订记录

## 待定决策（ADR 候选）

- **ADR-0001 候选：ASR 选型** — 本地 Whisper vs 云服务：医疗数据合规、中文识别效果、说话人分离能力、成本
- **ADR-0002 候选：模板格式** — 病历字段 Schema 与渲染模板如何绑定、如何支持科室自定义
- **ADR-0003 候选：数据隐私与合规** — 音频/病历留存策略、脱敏、能否走公有云（医疗数据敏感）
- **ADR-0004 候选：技术栈** — Python FastAPI vs Node/TypeScript；前后端是否分仓
