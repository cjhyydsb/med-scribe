# med-scribe

问诊语音 → 病历：医生与病人问诊对话录音自动转写，并按科室模板生成结构化电子病历初稿，供医生审核修改后导出。

**当前状态**：从上传录音到浏览器中编辑定稿、导出 PDF 的全流程已打通（转写与抽取默认使用假件，可分别启用内置的 FunASR 与本机 Ollama——见 [docs/integration.md](docs/integration.md)）。

## 目录

- [产品流程](#产品流程)
- [快速开始（假件模式）](#快速开始假件模式)
- [人工验收清单](docs/manual-acceptance.md)
- [接入真实模型（端口说明）](docs/integration.md)
- [架构与决策](#架构与决策)
- [开发工作流](#开发工作流)
- [契约记录（T1–T5 沉淀）](#契约记录t1t5-沉淀)
  - [问诊 API 总览](#问诊-api-总览)
  - [病历初稿抽取契约（Extractor 输出）](#病历初稿抽取契约extractor-输出)
  - [编辑与定稿（T4）](#编辑与定稿t4)
  - [PDF 导出（T5）](#pdf-导出t5)

## 产品流程

1. **录音采集** — 医生问诊时录制医患对话（浏览器/手机录音，或上传音频文件）
2. **语音转写（ASR）** — 语音转文字，区分医生/患者说话人（说话人分离）
3. **信息抽取（LLM）** — 从对话转写中抽取病历字段：主诉、现病史、既往史、过敏史、查体、辅助检查、诊断、处置方案等
4. **模板渲染** — 按科室/病种病历模板填充，生成病历初稿
5. **医生审核** — 医生在编辑器中修改确认
6. **导出** — 打印 / PDF / 对接院内系统

## 快速开始（假件模式）

假件模式下**不依赖任何模型、不需要 GPU**，从干净克隆到浏览器可用只需一台装了 Python 和 Node.js 的 Windows 电脑。

### 前置条件

- Windows（中文环境，控制台代码页 936）
- [Python](https://www.python.org/downloads/) 3.11+，已加入 PATH（`python --version` 可用）
- [Node.js](https://nodejs.org/) 20+，已加入 PATH（`npm --version` 可用）

### 一键启动

```bat
git clone https://github.com/cjhyydsb/med-scribe.git
cd med-scribe
start.bat
```

`start.bat` 会完成从零到可用的全部步骤：创建后端虚拟环境并安装依赖（默认源失败自动改用清华镜像）→ 安装前端依赖（默认源失败自动改用 npmmirror 镜像）→ 首次运行做一次前端构建自检 → 启动后端 <http://127.0.0.1:8000> 与前端 <http://localhost:5173> → 两个服务就绪后自动打开浏览器。停止服务：关闭弹出的"med-scribe 后端 / 前端"两个命令行窗口。

> 注：`start.bat` 为 GBK 编码（配合中文 Windows 控制台），请勿以 UTF-8 重新保存，否则中文提示会乱码。

### 手动启动（逐条执行）

后端（FastAPI，数据落在 `backend/data/`）：

```bat
cd backend
python -m venv .venv                     :: 首次
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

前端（另开一个终端；开发模式把 `/api` 代理到后端 8000）：

```bat
cd frontend
npm install                              :: 首次
npm run dev                              :: http://localhost:5173
```

### 运行测试与构建

后端测试主缝为 HTTP API（FastAPI TestClient），通过端口注入假 Transcriber 与假 Extractor，不依赖任何本地模型：

```bat
cd backend
.venv\Scripts\python -m pytest
```

前端类型检查与打包：

```bat
cd frontend
npm run build
```

### 上手体验

启动后浏览器打开 <http://localhost:5173>：上传一个 mp3/m4a/wav 录音 → 页面自动轮询，转写与初稿就绪后展示转写分段（带说话人徽标）与 8 字段病历初稿 → 逐字段编辑、填患者信息 → 保存定稿 → 查看初稿/定稿差异 → 导出 PDF。假件模式下上传任何合法音频都返回同一段内置示例转写。

界面逐项点验步骤见 **[docs/manual-acceptance.md](docs/manual-acceptance.md)**（人工验收清单——GUI 层未做过自动化验证，请按清单确认）。

## 接入真实模型

转写（FunASR）与抽取（Ollama）各为一个端口，替换假实现不改任何 API 与前端。内置转写适配器用 `TRANSCRIPTION_IMPL=funasr` 启用（SeACo-Paraformer + CAM++），默认使用假件。抽取的 Ollama 真实现已内置（`backend/app/ollama_extractor.py`，设 `EXTRACTION_IMPL=ollama` + `OLLAMA_BASE_URL` / `OLLAMA_MODEL` 启用）；接口签名、注入点、输出契约红线与启用步骤清单见 **[docs/integration.md](docs/integration.md)**。真实模型的安装、拉取与质量验证由使用者自行完成。

## 架构与决策

- 架构：[docs/architecture.md](docs/architecture.md)
- 技术选型与红线以 ADR 记录：[docs/adr/](docs/adr/)（本地部署数据不出服务器 / FastAPI+React / 诊室电脑部署 / 字段不编造 / FunASR 选型 / LLM 双档制）
- 术语表：[GLOSSARY.md](GLOSSARY.md)

## 开发工作流

本仓库配置了 agent skills（见 [AGENTS.md](AGENTS.md)），推荐流程：

- `/grill-me`、`/to-questionnaire` — 细化需求
- `/to-spec` — 生成规格文档
- `/to-tickets` — 拆分为 GitHub issues
- `/triage` — issue 分诊

## 契约记录（T1–T5 沉淀）

以下各节是已实现票沉淀下来的接口与数据契约，改动前先读。

### 问诊 API 总览

| 方法与路径 | 说明 |
|---|---|
| `GET /api/consultations` | 问诊列表 |
| `POST /api/consultations` | 上传音频（multipart `file`，mp3/m4a/wav，魔数校验）创建问诊，201 |
| `GET /api/consultations/{id}` | 问诊详情：状态、转写分段、`draft`（初稿快照）/`working_draft`（工作副本）/`final`（定稿）/`patient`（患者信息） |
| `PUT /api/consultations/{id}/draft-fields/{field_key}` | 编辑工作副本单字段（仅 draft_ready 态；空文本=清空该字段） |
| `PUT /api/consultations/{id}/patient` | 手填患者姓名/性别/年龄 |
| `POST /api/consultations/{id}/finalize` | 保存定稿（draft_ready → finalized） |
| `GET /api/consultations/{id}/diff` | 初稿与定稿的字段级差异（仅 finalized 态） |
| `GET /api/consultations/{id}/export.pdf` | 导出定稿 PDF（仅 finalized 态，否则 409；不存在 404） |
| `DELETE /api/consultations/{id}` | 删除问诊及其全部关联数据，204 |

交互式文档（Swagger UI）：<http://127.0.0.1:8000/docs>。状态机：`pending → transcribing → transcribed → extracting → draft_ready → finalized`，任一环节失败落 `failed`（详情带中文错误消息）。

### 病历初稿抽取契约（Extractor 输出）

- **端口**：`backend/app/extraction.py` 的 `Extractor`（`extract(带 ID 的转写分段列表) → Draft`），与 `Transcriber` 端口对称，经 `create_app(config, transcriber, extractor)` 注入（见 `backend/app/main.py`）。
- **契约**：`backend/app/contracts/draft.schema.json`（JSON Schema，代码经 `app/contracts` 引用并校验）。初稿恒含 8 个病历字段（主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见）；每个非空字段值为 `{text, anchor_segment_ids}`，锚点指向真实存在的转写分段 ID；对话未提及的字段输出 `null`（ADR-0004 禁止编造）。**真实 LLM 接入方（如 Ollama structured output）按此契约实现 Extractor 即可替换假件**；schema 使用本地 `$defs/$ref`，在 Ollama `format` 中使用时可内联展开。
- **假实现**：`backend/app/fake_extractor.py`，按确定性关键词规则生成字段值与锚点，测试可完全预测。
- **管线**：转写完成（transcribed）后自动进入抽取（extracting）→ 初稿就绪（draft_ready）；任一环节失败落 failed。初稿按字段落库于 `draft_fields` 表（每字段一行，含锚点 JSON），支撑后续编辑定稿的字段级保存。

### 编辑与定稿（T4）

初稿就绪后医生在表单中逐字段修订，确认后保存定稿。三个版本并存、互不覆盖：

- **初稿快照**（`draft_fields` 表）：系统首次生成的内容，**不可变**，编辑与定稿均不改动；
- **工作副本**（`draft_working_fields` 表）：表单当前编辑内容，定稿前可反复修改；
- **定稿**（`final_fields` 表）：保存定稿时工作副本的冻结版本，另含 `finalized` 状态。

API（详情 `GET /api/consultations/{id}` 同时返回 `draft`（快照）、`working_draft`（工作副本）、`final`（定稿）与 `patient`（患者信息），均为"8 键恒在、空字段为 null"的对象）：

- `PUT /api/consultations/{id}/draft-fields/{field_key}` — 编辑单个字段（仅 draft_ready 态，空文本清空该字段；编辑保留原锚点，手填字段锚点为空）
- `PUT /api/consultations/{id}/patient` — 手填患者姓名/性别/年龄（问诊级元数据，不参与抽取）
- `POST /api/consultations/{id}/finalize` — 保存定稿（draft_ready → finalized，定稿后表单锁定）
- `GET /api/consultations/{id}/diff` — 初稿与定稿的字段级差异，只列真正改动的字段：`{"changes": [{"field_key", "draft_text", "final_text"}]}`（null 表示"对话未提及"/已清空）

删除问诊时以上新表随 consultation_id 级联清理。

### PDF 导出（T5）

定稿后在服务端渲染通用门诊病历版式的 PDF，浏览器可预览与下载：

- **端点**：`GET /api/consultations/{id}/export.pdf`，返回 `application/pdf`（`Content-Disposition: inline`，中文文件名按 RFC 5987 编码，形如 `门诊病历-张三.pdf`）。仅 `finalized` 态可导出：未定稿返回 409，问诊不存在返回 404。
- **渲染**：`backend/app/pdf_export.py`，**ReportLab**（纯 Python，无 GTK 依赖，Windows 离线可用）+ Windows 系统中文字体（依次尝试微软雅黑/宋体/黑体/等线，ttc 用 `subfontIndex`），字体子集嵌入 PDF，无乱码。数据用 `final`（定稿 8 字段）+ `patient` + `created_at`。
- **版式**：页眉机构名占位（"××诊所 门诊病历"）→ 患者信息区（姓名/性别/年龄，未填显示"未填写"）→ 8 字段按门(急)诊病历标准顺序（主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见，标签加粗，空字段显示"对话未提及"，与界面文案一致）→ 落款日期（问诊建档日期）。
- **前端**：详情页定稿区提供"导出 PDF"按钮，直接打开导出地址预览/下载。
- **测试**：`backend/tests/test_pdf_export.py` 覆盖鉴权边界（仅定稿可导出）与版式内容——用 pypdf 提取 PDF 文本，断言页眉、患者姓名、8 字段标签按标准顺序出现、空值占位与落款日期。
