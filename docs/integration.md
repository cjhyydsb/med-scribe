# 端口接入说明：Transcriber / Extractor

本文面向要把**假实现**替换为**真实模型**（FunASR 转写 / Ollama 抽取）的使用者：两个端口的接口签名、注入点、输出契约与红线、替换/启用步骤清单。**抽取端口已内置 Ollama 真实现**（`backend/app/ollama_extractor.py`，环境变量开关启用，见下文）；转写的 FunASR 真实现与两者的模型安装、拉取、服务部署由使用者自行完成，不在本仓库交付范围内（本仓库保证假件模式下全流程可用、端口契约稳定）。

配套速查笔记（已收录进仓库，覆盖"怎么用"的 API 细节）：

- [docs/research/funasr-usage.md](research/funasr-usage.md) — FunASR：模型别名→完整 ID 映射、`AutoModel` 完整调用代码（VAD/热词 ASR/标点/CAM++ 分离）、hotword 参数、输出结构（`sentence_info` 与 `spk`）、Windows pip 安装顺序与常见报错、模型离线预置、GPU/CPU 切换。
- [docs/research/ollama-structured-output.md](research/ollama-structured-output.md) — Ollama 结构化输出：版本要求（`format`=JSON Schema 需服务端 ≥v0.5.0，`think` 参数需 ≥v0.9.0）、`format=schema` 用法、Python `ollama` 库写法、qwen3 关闭 thinking 的三种方法、`think`+`format` 组合 bug 的规避顺序、few-shot 提示组合写法。

选型依据见 [docs/adr/0005-asr-funasr-paraformer-cam-pp.md](adr/0005-asr-funasr-paraformer-cam-pp.md) 与 [docs/adr/0006-llm-dual-track.md](adr/0006-llm-dual-track.md)。

## 总览：两个端口与注入点

转写与抽取各定义为一个 `Protocol`（结构化接口），经 `create_app` 注入，业务代码只依赖端口、不依赖具体实现：

```python
# backend/app/main.py
def create_app(config: AppConfig, transcriber: Transcriber, extractor: Extractor) -> FastAPI
```

- `AppConfig(db_path, audio_dir)`：SQLite 数据库路径与音频存储目录（`backend/app/config.py`）。
- `uvicorn app.main:app` 的默认入口 `_default_app()`：转写注入**假实现**（`FakeTranscriber`）；抽取实现经环境变量 `EXTRACTION_IMPL` 选择——默认 `fake`（`FakeExtractor`，行为与现状一致），设为 `ollama` 则注入 `OllamaExtractor`（见下文），数据落在 `backend/data/`。
- 替换真实实现 = 写一个类、经 `create_app` 注入（或环境变量选择），**HTTP API、数据库与前端全部不变**。

调用链与状态机（`backend/app/service.py`）：上传 → `pending` → 后台线程转写 `transcribing` → `transcribed` → 后台线程抽取 `extracting` → `draft_ready`；任一环节抛异常，问诊落 `failed` 并记录错误消息。转写/抽取在线程池（`max_workers=2`）中执行，可以阻塞运行——真实模型按**最多 2 个问诊并发**评估内存/显存。

## Transcriber 端口（音频 → 带说话人的转写分段）

定义在 `backend/app/transcription.py`：

```python
class Transcriber(Protocol):
    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]: ...

@dataclass(frozen=True)
class TranscriptSegment:
    speaker: str    # 说话人：医生 / 患者 / 其他（词汇表约定，前端按此渲染徽标）
    start_ms: int   # 起始时间（毫秒）
    end_ms: int     # 结束时间（毫秒）
    text: str
```

要点（替换前必读）：

- **输入**：音频已通过上传校验（扩展名 mp3/m4a/wav + 魔数检查）并落盘，传入的是磁盘上的文件路径；直接读即可。
- **输出**：分段列表按时间顺序；`speaker` 取 `医生` / `患者` / `其他` 之一（前端样式按这三个值区分）。
- **异常**：任何异常都会被 `ConsultationService` 捕获，问诊标记 `failed`、错误消息形如 `转写失败：{原异常}`——真实现抛出有意义的中文异常即可，不需要自己管状态。
- **耗时**：同步阻塞调用即可（后台线程内），假件模式下毫秒级返回；真实 FunASR 视音频长度与硬件为分钟级。

假实现 `backend/app/fake_transcriber.py`：不读音频内容，固定返回一段"咳嗽低烧"问诊示例转写（5 个分段）。

### 替换为 FunASR 真实现的步骤清单

1. 在**后端虚拟环境**安装（顺序：先 torch 再 funasr，国内加镜像）：
   ```bash
   cd backend
   .venv\Scripts\pip install torch torchaudio
   .venv\Scripts\pip install funasr modelscope
   ```
   GPU 机器改装 CUDA 版 torch（见笔记§3）。若遇 `ctc-segmentation` 编译失败，需装 Microsoft C++ Build Tools（见笔记§3）。
2. 新建 `backend/app/funasr_transcriber.py`，实现 `transcribe(audio_path)`：
   - `AutoModel(model="paraformer-zh", vad_model="fsmn-vad", punc_model="ct-punc", spk_model="cam++", disable_update=True, device=...)`——别名与完整 ID 对应关系见笔记§0；
   - `model.generate(input=str(audio_path), sentence_timestamp=True, hotword="<科室词表，空格分隔>")`；
   - 从 `res[0]["sentence_info"]` 取每句的 `start`/`end`/`text`/`spk`（键名因模型而异，先打印实测；**spk 是聚类局部编号，必须自己按业务规则映射为 医生/患者**，如提问句式、说话时长占比）；
   - 映射成 `TranscriptSegment(speaker=..., start_ms=..., end_ms=..., text=...)` 返回；
   - 非 wav 输入是否内置解码未证实，稳妥做法是入口处先转 16k 单声道 wav（见笔记§3）。
3. 修改 `backend/app/main.py` 的 `_default_app()`，把 `FakeTranscriber()` 换成 `FunASRTranscriber()`（建议按环境变量开关切换，保留假件模式用于测试）。
4. 上传真实问诊录音验证转写质量（CER、说话人归属），**这一步由使用者完成**。

## Extractor 端口（转写分段 → 病历初稿）

定义在 `backend/app/extraction.py`：

```python
class Extractor(Protocol):
    def extract(self, segments: list[TranscriptSegmentWithId]) -> Draft: ...
```

- 输入 `TranscriptSegmentWithId`：比 `TranscriptSegment` 多一个 `id`，即数据库 `transcript_segments.id`——**锚点引用的就是它**，做 prompt 时务必把 id 随分段一起给模型。
- 输出 `Draft`：固定 8 键（`chief_complaint` / `present_illness` / `past_history` / `allergy_history` / `physical_examination` / `auxiliary_examination` / `diagnosis` / `treatment_plan`，对应主诉/现病史/既往史/过敏史/查体/辅助检查/诊断/处理意见），每个键为 `DraftFieldValue(text, anchor_segment_ids)` 或 `None`。

### 输出契约：backend/app/contracts/draft.schema.json

契约即 JSON Schema，代码经 `app/contracts` 加载并校验（`validate_draft_payload`）。要点：

- 8 个字段键**恒在**（`required` 全列、`additionalProperties: false`）；
- 每个字段二选一：
  - `null` —— **对话未提及**（ADR-0004 红线：禁止按医学常识编造，宁可留空）；
  - `{"text": 非空字符串, "anchor_segment_ids": [≥1 的整数，去重]}` —— 锚点必须指向**真实存在的** `transcript_segments.id`；
- schema 使用本地 `$defs/$ref`；在 Ollama `format` 中使用时需**内联展开**（`$ref` 属高级关键字，Ollama 未承诺支持，见笔记§2）。

运行时双重校验（`ConsultationService._check_draft`）：先按此 schema 校验 payload，再校验每个锚点 id 是否存在于本问诊的转写分段中；**任一违规 → 整个问诊落 `failed`**（错误消息 `初稿生成失败：…`）。真实现必须在返回前把模型输出的锚点过滤/映射到输入分段真实携带的 id。

假实现 `backend/app/fake_extractor.py`：确定性关键词规则（按说话人+关键词命中生成固定样例文本，锚点取命中分段），未命中输出 `None`，测试可完全预测。

> **红线提醒**：假 Extractor 的字段文本是固定样例、**不源自转写内容**——真实实现输出的字段文本必须**只来自转写分段本身的措辞**（改写/摘要可以，凭医学常识补足不可以），对话未提及一律输出 `null`（ADR-0004 禁编造）。

### 启用已内置的 Ollama 真实现（backend/app/ollama_extractor.py）

仓库已交付 `OllamaExtractor`，与假件同形、经同一 Extractor 端口注入，启用只需三步：

1. 安装 Ollama ≥ v0.5.0（要用 `think` 参数则 ≥ v0.9.0），按 ADR-0006 拉取模型（开发档 `qwen3.6:35b-a3b` / 部署档 `Qwen3-8B`），在后端虚拟环境 `pip install ollama`（fake 档不装也不影响）。
2. 设置环境变量后启动后端：
   ```bat
   set EXTRACTION_IMPL=ollama
   set OLLAMA_BASE_URL=http://127.0.0.1:11434
   set OLLAMA_MODEL=qwen3.6:35b-a3b
   .venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   - `EXTRACTION_IMPL`：`fake`（默认，行为与现状完全一致）| `ollama`；其他值启动即报错。
   - `OLLAMA_BASE_URL`：产品只接受 HTTP(S) 回环地址，默认 `http://127.0.0.1:11434`；`localhost` 固定连接 `127.0.0.1`。客户端不使用环境代理、不跟随重定向。非本机目标启动即报错；公开基准跑批的地址配置不受影响（ADR-0009）。
   - `OLLAMA_MODEL`：本机模型名，默认 `qwen3.6:35b-a3b`（ADR-0006 开发档）。请连接由诊室管理的本机 Ollama，禁用其云功能（`OLLAMA_NO_CLOUD=1`），不要用转发服务代替。
3. 用真实问诊转写验证抽取质量（8 字段召回、锚点正确性、未提及字段不编造），**这一步由使用者完成**。

实现要点（与契约/笔记对应）：

- 走 ollama Python 库**原生 API**（`Client(host=...).chat`，不走 OpenAI 兼容层，ADR-0006）。
- `format` 传**契约的程序化内联展开视图**：`app.contracts.inline_schema_refs` 递归展开 `$defs/$ref`（ADR-0008 契约唯一源，代码中不存在第二份手抄 schema）；schema 同时作为文本进 system prompt（官方建议双保险）。
- `options={"temperature": 0}`：抽取任务确定性优先。
- system prompt 写清规则：只依据转写、缺失输出 `null`（ADR-0004）、说话人标记仅供参考、分段带编号、每字段给出引用的分段编号；user prompt 把分段逐条拼成 `[id] 说话人: 文本`，让模型能回填锚点 id。
- **锚点校验**：模型输出的分段编号逐个对照输入分段真实 id，不实者剔除（字符串数字宽松转换、去重）；锚点全被剔除的字段降为 `null` 并累计计数（实例属性 `dropped_anchor_field_count` / `removed_anchor_id_count`，供评测报告读取）。
- 输出出口前经 `validate_draft_payload` 自校验，违规抛错 → 问诊落 `failed`（与假件同一红线）。
- 传输层可注入：构造参数 `transport` 传 chat 可调用即可 mock 测试（`backend/tests/test_ollama_extractor.py`），默认延迟导入 ollama 库。
- `think` 与 `format` 的组合按笔记§4 顺序真机冒烟后写死在代码注释里（`backend/app/ollama_extractor.py` 顶部）。

## 替换后的回归验证

真实实现接入前后，都可跑存量测试确认端口契约未被破坏（测试经 `create_app` 注入假件，不依赖真实模型）：

```bash
cd backend
.venv\Scripts\python -m pytest
```

前端不受任何影响：`npm run dev` 照常，上传 → 转写 → 初稿 → 编辑定稿 → 导出流程不变（真实模型下"转写中/生成初稿中"阶段会真实耗时，前端轮询逻辑相同）。
