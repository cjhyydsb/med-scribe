# med-scribe

问诊语音 → 病历：医生与病人问诊对话录音自动转写，并按科室模板生成结构化电子病历初稿，供医生审核修改后导出。

## 产品流程

1. **录音采集** — 医生问诊时录制医患对话（浏览器/手机录音，或上传音频文件）
2. **语音转写（ASR）** — 语音转文字，区分医生/患者说话人（说话人分离）
3. **信息抽取（LLM）** — 从对话转写中抽取病历字段：主诉、现病史、既往史、过敏史、查体、辅助检查、诊断、处置方案等
4. **模板渲染** — 按科室/病种病历模板填充，生成病历初稿
5. **医生审核** — 医生在编辑器中修改确认
6. **导出** — 打印 / PDF / 对接院内系统

## 架构草案

见 [docs/architecture.md](docs/architecture.md)。技术选型尚未定案，待需求细化后用 ADR 记录决策。

## 开发工作流

本仓库配置了 agent skills（见 [AGENTS.md](AGENTS.md)），推荐流程：

- `/grill-me`、`/to-questionnaire` — 细化需求
- `/to-spec` — 生成规格文档
- `/to-tickets` — 拆分为 GitHub issues
- `/triage` — issue 分诊

## 本地运行

技术栈：后端 Python FastAPI + SQLite + 本地文件存储（`backend/`），前端 React + Vite（`frontend/`）。全部数据保存在本机（`backend/data/`），无外部服务。

### 一键启动（Windows）

双击或执行根目录的 `start.bat`：首次运行会自动创建后端虚拟环境、安装前后端依赖，然后启动后端（http://127.0.0.1:8000）与前端（http://localhost:5173），并打开浏览器。

### 手动启动

后端：

```bash
cd backend
python -m venv .venv                # 首次
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

前端（另开一个终端）：

```bash
cd frontend
npm install                         # 首次
npm run dev                         # http://localhost:5173，/api 代理到后端 8000
```

## 运行测试

测试主缝为后端 HTTP API（FastAPI TestClient），通过端口注入假 Transcriber 与假 Extractor，不依赖任何本地模型：

```bash
cd backend
.venv\Scripts\python -m pytest
```

## 病历初稿抽取契约（Extractor 输出）

- **端口**：`backend/app/extraction.py` 的 `Extractor`（`extract(带 ID 的转写分段列表) → Draft`），与 `Transcriber` 端口对称，经 `create_app(config, transcriber, extractor)` 注入（见 `backend/app/main.py`）。
- **契约**：`backend/app/contracts/draft.schema.json`（JSON Schema，代码经 `app/contracts` 引用并校验）。初稿恒含 8 个病历字段（主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见）；每个非空字段值为 `{text, anchor_segment_ids}`，锚点指向真实存在的转写分段 ID；对话未提及的字段输出 `null`（ADR-0004 禁止编造）。**真实 LLM 接入方（如 Ollama structured output）按此契约实现 Extractor 即可替换假件**；schema 使用本地 `$defs/$ref`，在 Ollama `format` 中使用时可内联展开。
- **假实现**：`backend/app/fake_extractor.py`，按确定性关键词规则生成字段值与锚点，测试可完全预测。
- **管线**：转写完成（transcribed）后自动进入抽取（extracting）→ 初稿就绪（draft_ready）；任一环节失败落 failed。初稿按字段落库于 `draft_fields` 表（每字段一行，含锚点 JSON），支撑后续编辑定稿的字段级保存。

## 编辑与定稿（T4）

初稿就绪后医生在表单中逐字段修订，确认后保存定稿。三个版本并存、互不覆盖：

- **初稿快照**（`draft_fields` 表）：系统首次生成的内容，**不可变**，编辑与定稿均不改动；
- **工作副本**（`draft_working_fields` 表）：表单当前编辑内容，定稿前可反复修改；
- **定稿**（`final_fields` 表）：保存定稿时工作副本的冻结版本，另含 `finalized` 状态。

API（详情 `GET /api/consultations/{id}` 同时返回 `draft`（快照）、`working_draft`（工作副本）、`final`（定稿）与 `patient`（患者信息），均为"8 键恒在、空字段为 null"的对象）：

- `PUT /api/consultations/{id}/draft-fields/{field_key}` — 编辑单个字段（仅 draft_ready 态，空文本清空该字段；编辑保留原锚点，手填字段锚点为空）
- `PUT /api/consultations/{id}/patient` — 手填患者姓名/性别/年龄（问诊级元数据，不参与抽取）
- `POST /api/consultations/{id}/finalize` — 保存定稿（draft_ready → finalized，定稿后表单锁定）
- `GET /api/consultations/{id}/diff` — 初稿与定稿的字段级差异，只列真正改动的字段：`{"changes": [{"field_key", "draft_text", "final_text"}]}`（null 表示"对话未提及"/已清空）

**T5（PDF 导出）应使用**：`final`（定稿 8 字段）+ `patient`（姓名/性别/年龄）+ 问诊元数据（`audio_file_name`/`created_at`）；差异对比用 `diff` 端点。删除问诊时以上新表随 consultation_id 级联清理。

## PDF 导出（T5）

定稿后在服务端渲染通用门诊病历版式的 PDF，浏览器可预览与下载：

- **端点**：`GET /api/consultations/{id}/export.pdf`，返回 `application/pdf`（`Content-Disposition: inline`，中文文件名按 RFC 5987 编码，形如 `门诊病历-张三.pdf`）。仅 `finalized` 态可导出：未定稿返回 409，问诊不存在返回 404。
- **渲染**：`backend/app/pdf_export.py`，**ReportLab**（纯 Python，无 GTK 依赖，Windows 离线可用）+ Windows 系统中文字体（依次尝试微软雅黑/宋体/黑体/等线，ttc 用 `subfontIndex`），字体子集嵌入 PDF，无乱码。数据用 `final`（定稿 8 字段）+ `patient` + `created_at`。
- **版式**：页眉机构名占位（"××诊所 门诊病历"）→ 患者信息区（姓名/性别/年龄，未填显示"未填写"）→ 8 字段按门(急)诊病历标准顺序（主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见，标签加粗，空字段显示"对话未提及"，与界面文案一致）→ 落款日期（问诊建档日期）。
- **前端**：详情页定稿区提供"导出 PDF"按钮，直接打开导出地址预览/下载。
- **测试**：`backend/tests/test_pdf_export.py` 覆盖鉴权边界（仅定稿可导出）与版式内容——用 pypdf 提取 PDF 文本，断言页眉、患者姓名、8 字段标签按标准顺序出现、空值占位与落款日期。

## 当前状态（T5 PDF 导出）

已打通：上传问诊录音（mp3/m4a/wav）→ 校验落盘 → 创建问诊 → 异步转写 → 自动抽取 → 前端轮询 → 详情页展示转写分段与病历初稿表单，**初稿可逐字段编辑保存、手填患者姓名/性别/年龄、一键保存定稿；定稿后表单锁定为只读，可查看初稿与定稿的字段级差异（改前/改后），初稿快照永久留存；定稿可一键导出服务端渲染的门诊病历 PDF（浏览器预览/下载）**（点击"转写依据"跳转并高亮对应转写分段，未提及字段显示"对话未提及"）。当前转写与抽取均为**假实现**（`backend/app/fake_transcriber.py`、`backend/app/fake_extractor.py`）；真实 FunASR 转写与 Ollama LLM 抽取在后续票替换同一端口。
