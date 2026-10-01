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

测试主缝为后端 HTTP API（FastAPI TestClient），通过端口注入假 Transcriber，不依赖任何本地模型：

```bash
cd backend
.venv\Scripts\python -m pytest
```

## 当前状态（T1 行走骨架）

已打通：上传问诊录音（mp3/m4a/wav）→ 校验落盘 → 创建问诊 → 异步转写任务 → 前端轮询 → 列表页/详情页展示转写分段。当前转写使用**假 Transcriber**（固定返回示例分段，见 `backend/app/fake_transcriber.py`）；真实 FunASR 转写在后续票替换同一 `Transcriber` 端口（`backend/app/transcription.py`）。
