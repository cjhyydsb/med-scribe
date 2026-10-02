# Ollama 结构化输出实现笔记（format=JSON Schema + qwen3 关 thinking）

> 来源说明：本文件由仓库外的实现环境速查笔记原样收录（2026-10-01），供接入真实模型时随仓库查阅。
> 面向实现工程师的 API 用法速查。所有关键论断附来源 URL；无法确证的点标注 **未证实**。
> 配套选型结论见仓库 `docs/research/local-asr-llm-options.md`。

---

## 1. 版本要求 与 本机版本查看

| 能力 | 最低服务端版本 | 说明 |
|---|---|---|
| `format` 传**完整 JSON Schema**（grammar 约束） | **v0.5.0**（2024-12-04 发布） | 该版本 headline feature（[GitHub Release v0.5.0](https://github.com/ollama/ollama/releases/tag/v0.5.0)、[官方博客 2024-12-06](https://ollama.com/blog/structured-outputs)） |
| `think` 参数（开关 thinking） | **v0.9.0**（2025-05-29 发布） | 支持 DeepSeek R1 / Qwen3（[GitHub Release v0.9.0](https://github.com/ollama/ollama/releases/tag/v0.9.0)、[官方博客](https://ollama.com/blog/thinking)） |
| Python 库 `think=` 参数 | ollama-python **v0.5.0+**（第三方文章称与 server v0.9.0 同步达到 parity，**未从官方 release notes 直接证实**，来源：[dev.to](https://dev.to/jonigl/ollamas-new-thinking-mode-in-less-than-5-minutes-13ig)） | 当前最新库 0.6.3（2026-09-29，Python ≥3.8，[PyPI](https://pypi.org/project/ollama/)） |

**查看本机版本：**

```bash
ollama --version          # 或 ollama -v，输出形如 "ollama version is 0.31.1"
curl http://localhost:11434/api/version   # 服务端运行中时的 REST 查询
```

（来源：[simplified.guide 版本查看](https://www.simplified.guide/ollama/version-check)。注意 CLI 与后台服务可能版本不一致，升级后要重启服务。）

其他约束：
- **Ollama Cloud 不支持 structured outputs**（本地部署不受影响，[官方文档](https://docs.ollama.com/capabilities/structured-outputs)）
- v0.5.0 release notes 声称 OpenAI 兼容端点也支持，但社区有跟进 issue（调研报告引 [#10001](https://github.com/ollama/ollama/issues/10001)）；**结论：直接走原生 `/api/chat` 或 Python ollama 库**，不走 OpenAI 兼容层

---

## 2. `format=<完整 JSON Schema>` 用法

### 原生 REST API（curl）

```bash
curl -X POST http://localhost:11434/api/chat -H "Content-Type: application/json" -d '{
  "model": "qwen3.6:35b-a3b",
  "messages": [{"role": "user", "content": "从以下问诊转写中抽取病历字段..."}],
  "stream": false,
  "format": {
    "type": "object",
    "properties": {
      "chief_complaint": {"type": "string"},
      "medications": {"type": "array", "items": {"type": "string"}}
    },
    "required": ["chief_complaint", "medications"]
  }
}'
```

（结构与官方文档 curl 示例一致，[docs.ollama.com/capabilities/structured-outputs](https://docs.ollama.com/capabilities/structured-outputs)、[官方博客](https://ollama.com/blog/structured-outputs)）

### Python ollama 库（推荐写法：Pydantic 生成 schema）

官方示例（[ollama-python/examples/structured-outputs.py](https://github.com/ollama/ollama-python/blob/main/examples/structured-outputs.py)，示例要点经官方文档复核）：

```python
from ollama import chat
from pydantic import BaseModel

class FriendInfo(BaseModel):
    name: str
    age: int
    is_available: bool

class FriendList(BaseModel):
    friends: list[FriendInfo]

response = chat(
    model='llama3.1:8b',
    messages=[{'role': 'user', 'content': 'Aaron has two friends...'}],
    format=FriendList.model_json_schema(),   # 直接传 Pydantic 生成的 JSON Schema dict；等价于手写 raw schema dict
    options={'temperature': 0},              # 官方建议：抽取任务设 0，确定性更强
)

friends = FriendList.model_validate_json(response.message.content)   # content 是 JSON 字符串
print(friends)
```

要点：
- `format` 两种取值：字符串 `"json"`（仅保证是合法 JSON）或 **JSON Schema 对象/dict**（grammar 约束采样，保证符合 schema：类型/required/数组 items/enum）。官方文档：`ChatRequest.format` — "Can be `json` or a JSON schema"（[API 文档](https://docs.ollama.com/api/chat)）
- `response.message.content` 是**字符串**，用 `json.loads()` 或 `model_validate_json()` 解析
- 底层是 grammar-constrained decoding，不是"生成后解析"（[技术原理分析](https://blog.danielclayton.co.uk/posts/ollama-structured-outputs)）
- 官方提示：**最好把 schema 也作为文本放进 prompt 里**，让模型"知道"要输出什么（"ideal to also pass the JSON schema as a string in the prompt"）
- 已验证支持的 schema 特性：`type`（string/integer/float/boolean）、object/properties、array+items、required、enum（Pydantic `Literal`）、Optional/nullable（`str | None`）。**高级关键字（$ref、oneOf、嵌套 enum 对象等）官方未列支持清单——未证实，建议 schema 保持朴素扁平**，复杂结构拆多次抽取

---

## 3. qwen3 系关闭 thinking

### 方法 1（推荐）：API `think=False`

```python
from ollama import chat

response = chat(
    model='qwen3.6:35b-a3b',
    messages=[...],
    format=MedicalRecord.model_json_schema(),
    # think=False,        # 见第 4 节：与 format 组合在新版有 bug，先用默认行为实测
)
```

- 服务端 v0.9.0+：`/api/chat`、`/api/generate` 均接受 `"think": true/false`；thinking 内容在独立的 `message.thinking` 字段返回（[Release v0.9.0](https://github.com/ollama/ollama/releases/tag/v0.9.0)）
- `think` 取值：`true` / `false` / `null`（用模型默认）/ 字符串档位（模型自定义，如 gpt-oss 的 "low"，数字不支持）（[官方 API 文档](https://docs.ollama.com/api/chat)、[thinking 文档](https://docs.ollama.com/capabilities/thinking)）
- **确认某模型是否支持/默认开 thinking**：调 `/api/show`，返回 `thinking` 对象（`values` 与 `default`）；`values: [false]` 即不支持。Qwen3 系在 Ollama 中默认开（社区普遍反馈；**qwen3.6:35b-a3b 的默认行为以本机 /api/show 为准，未证实**）
- CLI：`ollama run qwen3 --think=false`；交互会话内 `/set think` / `/set nothink`（注意这是 **Ollama 的 CLI 命令**，别和 Qwen 的 prompt 软开关混淆）（[官方博客](https://ollama.com/blog/thinking)）

### 方法 2：Qwen3 prompt 软开关 `/no_think`

在 **system 或 user prompt 末尾**追加 `/no_think`（关闭）或 `/think`（开启）。这是 Qwen3 chat template 约定的软开关，跨工具通用（[HF Qwen3 讨论](https://huggingface.co/Qwen/Qwen3-32B/discussions/9)）：

```python
messages = [
    {'role': 'system', 'content': '你是病历抽取引擎。只输出 JSON。/no_think'},
    ...
]
```

### 方法 3：Modelfile 固化（持久默认关）

```
FROM qwen3:8b
SYSTEM """你是病历抽取引擎。只输出 JSON。/no_think"""
```

```bash
ollama create qwen3-nothink -f Modelfile
```

社区做法，但有 issue 反馈对部分模型版本偶发无效（[ollama#14617](https://github.com/ollama/ollama/issues/14617)），**未证实**稳定性，作为备选。

### 抽取任务为什么要关 thinking

1. **CPU 延迟线性放大**：思考链动辄数百~数千 token，本机 CPU 只有 5-15 tok/s（估算），每次抽取多等数分钟，而 schema 受限抽取的准确率增益有限（调研报告结论）
2. **thinking 与 grammar 约束天然冲突**：`format` 用 grammar 限定输出只能是 JSON，思考文本根本无法出现在受限输出里；实测分析显示 `format='json'` + `think=True` 时回答直接开始、无 thinking 字段（[Zenn 分析](https://zenn.dev/7shi/articles/fa36989a04c9ed?locale=en)）
3. 输出形态目标就是"严格 JSON"，思考链对格式无贡献

---

## 4. 重要坑：`think` 与 `format` 的组合 bug

- **v0.18.0 + qwen3.5:27b**：`think=False` 会导致 `format` 结构化输出失效（省略 think 参数则正常）——[ollama#14850](https://github.com/ollama/ollama/issues/14850)
- **gemma4 同类问题**：[ollama#15260](https://github.com/ollama/ollama/issues/15260)（期望行为：think=false + format 应产出与省略 think 时相同的合法 JSON）

**实操建议（按顺序试）**：
1. 先**不带 think 参数**跑 `format`（多数情况下 grammar 约束会自然抑制思考输出，**未证实**所有版本如此，需实测）
2. 若 content 里混入思考文本或 JSON 不合法 → 加 `think=False` 再试
3. 仍异常 → system prompt 末尾加 `/no_think`（软开关走 chat template，不依赖 think 参数路径）
4. 无论哪种，解析前做防御：`content.strip()` 后先 `json.loads`，失败记录原始文本；**当前部署版本（qwen3.6 + 本机 ollama）到底哪种组合可靠，必须 A/B 实测后写死在代码里**

---

## 5. 结构化输出 + few-shot 提示的组合写法

组合示例（按官方文档推荐做法拼装：schema 进 prompt + temperature 0 + few-shot 对话样例；**非官方原文示例**）：

```python
import json
from typing import Literal
from ollama import chat
from pydantic import BaseModel

class Medication(BaseModel):
    name: str
    dose: str | None = None      # Optional 字段 -> nullable，官方支持
    frequency: str | None = None

class MedicalRecord(BaseModel):
    chief_complaint: str                      # 主诉
    present_illness: str                      # 现病史
    past_history: str | None = None           # 既往史
    medications: list[Medication]             # 用药
    allergies: list[str]                      # 过敏史
    severity: Literal['轻', '中', '重']        # enum -> 官方支持

schema = MedicalRecord.model_json_schema()

SYSTEM_PROMPT = (
    "你是门诊病历抽取引擎。从医生-患者对话转写中抽取字段。\n"
    "规则：只依据转写内容，不得编造；缺失字段填 null 或空数组；"
    "药名用通用名；转写中说话人标记[医生]/[患者]仅供参考。\n"
    "输出 JSON Schema 如下：\n" + json.dumps(schema, ensure_ascii=False)
)

def extract(transcript: str) -> MedicalRecord:
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        # ---- few-shot：一对样例（user 给输入，assistant 给期望输出）----
        {'role': 'user', 'content': '[医生]哪里不舒服？[患者]头疼三天了，吃了布洛芬也没用。[医生]药物过敏吗？[患者]对青霉素过敏。'},
        {'role': 'assistant', 'content': json.dumps({
            "chief_complaint": "头疼3天",
            "present_illness": "头痛3天，口服布洛芬后无缓解。",
            "past_history": None,
            "medications": [{"name": "布洛芬", "dose": None, "frequency": None}],
            "allergies": ["青霉素"],
            "severity": "中"
        }, ensure_ascii=False)},
        # ---- 真实输入 ----
        {'role': 'user', 'content': transcript},
    ]
    resp = chat(
        model='qwen3.6:35b-a3b',
        messages=messages,
        format=schema,                    # grammar 硬约束
        options={'temperature': 0},       # 确定性输出
        # think=False,                    # 见第 4 节，先实测再决定
    )
    return MedicalRecord.model_validate_json(resp.message.content)

record = extract("[医生]您怎么不舒服？[患者]胸口疼，闷得慌……")
print(record.model_dump_json())
```

few-shot 要点：
- few-shot 的 assistant 回复**必须严格符合 schema**（它们会主导模型的输出风格，包括归一化习惯如"头疼3天"的规范写法）
- 样例 1-2 对足够；CPU 上每个 token 都花时间（prompt 处理是瓶颈），不要堆样例
- 长转写（>10k token）时 few-shot 与长文本叠加会拖慢 prompt 处理，可改为"分段抽取+合并"（调研报告结论）
- schema 同时进 prompt（官方 tip）+ `format` 硬约束双保险

---

## 附：2026-10-02 本栈实测补充（#19）

- **think=False + format=schema 在 Ollama 0.35.0 + qwen3:8b 上组合正常**（2/2:
  grammar 约束保持,content 严格符合契约 schema,thinking 完全抑制,热态时延
  降至约 1/2.7）。§4 引用的组合 bug 未在本栈显现——§4 实操建议的第 2 步
  （加 think=False 再试）在本栈是安全选项。/no_think 软开关同样验证有效。
- 失控样本 imcs21-dev-0010 在 serve 重启后跨 2 个进程 4/4 未复现失控（含两次
  冷启动，冷启动生成跨进程完全一致）。详见 `docs/research/think-ab-2026-10-02.md`。

## 附：来源索引

- Ollama 官方 Structured Outputs 文档（format=schema、curl/Python 完整示例、temperature 0、Cloud 不支持）：https://docs.ollama.com/capabilities/structured-outputs
- 官方博客 Structured Outputs（2024-12-06）：https://ollama.com/blog/structured-outputs
- GitHub Release v0.5.0（JSON schema 约束为该版 headline）：https://github.com/ollama/ollama/releases/tag/v0.5.0
- API 文档（format 与 think 参数取值）：https://docs.ollama.com/api/chat
- Thinking 能力文档（think true/false/null/字符串、/api/show 的 thinking.values/default）：https://docs.ollama.com/capabilities/thinking
- 官方博客 Thinking（2025-05-30，CLI --think / /set nothink、API think 参数）：https://ollama.com/blog/thinking
- GitHub Release v0.9.0（think 参数引入，支持 Qwen3）：https://github.com/ollama/ollama/releases/tag/v0.9.0
- ollama-python 官方 structured-outputs 示例：https://github.com/ollama/ollama-python/blob/main/examples/structured-outputs.py
- ollama-python PyPI（0.6.3，Python≥3.8）：https://pypi.org/project/ollama/
- 版本查看命令：https://www.simplified.guide/ollama/version-check
- Qwen3 /think /no_think 软开关（HF 讨论）：https://huggingface.co/Qwen/Qwen3-32B/discussions/9
- think+format 冲突分析（Zenn）：https://zenn.dev/7shi/articles/fa36989a04c9ed?locale=en
- think=False 破坏 format 的 bug：https://github.com/ollama/ollama/issues/14850 、https://github.com/ollama/ollama/issues/15260
- Modelfile 固化 /no_think 及其不稳定 issue：https://github.com/ollama/ollama/issues/14617
- grammar 原理分析：https://blog.danielclayton.co.uk/posts/ollama-structured-outputs
