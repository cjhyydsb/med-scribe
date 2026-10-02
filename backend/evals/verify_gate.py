"""逐字段核验门（票 #29 / spec #26 T-C）：抽取后的独立核验 pass，对 run 目录后处理。

用法（在 backend/ 目录）：

    .venv/bin/python -m evals.verify_gate evals/data/runs/baseline-v3-20
        # 门控产物写 <源目录名>-gated 新 run 目录（默认输出）
    .venv/bin/python -m evals.verify_gate evals/data/runs/baseline-v3-20 \\
        --out evals/data/runs/baseline-v3-20-gated-8b --model qwen3:8b   # 8B 复测
    .venv/bin/python -m evals.verify_gate <run_dir> --refresh            # 忽略缓存重新核验

形态（spec #26 Implementation Decisions 定稿）：对 run 目录的后处理 pass——不动产品
状态机、不改 draft_ready 判定，门控产物写**新 run 目录**（复制 + 变换），源 run 目录
逐字节不动（A/B 对照组红线）。这样 A/B 可直接作用于既有 baseline 产物，且与 #28 的
跑批载具改造零冲突（不挂接跑批管线，不改 think_ab / few-shot / run.py 臂装配）。

核验器协议：核验器模型与抽取模型解耦（独立可配置，默认 qwen3.6:35b-a3b 验证上限，
--model qwen3:8b 复测部署可行性）。逐非空字段核验两项：

- 锚点支撑：字段全部内容是否都能在问诊转写中找到依据（允许同义/归纳改写）；
- 字段归属口径：字段内容是否归属该字段（口径为抽取引擎 system prompt 的对齐
  修正版——三处刻意分歧见 _FIELD_SCOPE_DOC 注释，非逐字同源）。

两项均通过才保留；任一不通过 → 字段降 null（「对话未提及」的产物表示即 null）并
计数（逐字段核验结论 + 理由落 run 产物），draft_ready 不受阻塞。单次调用覆盖一样本
全部非空字段（JSON Schema 约束输出、think=false、temperature 0，#19 已验证本栈安全）。

术语约定（本模块统一）：**核验器**（FieldVerifier，模型 + 可注入传输）/**核验层**/
**核验**（动作）/「判定」仅指逐字段核验结论（通过/不通过）。历史 JSON 键
judge_model / judge_status 的语义 = 核验器模型 / 核验器状态——键名保持稳定以维持
既有门控 run 产物可比性，不改键只在文档注明。

失败处置：核验传输失败/响应不合法（重试一次后）→ 中止并抛 VerifierUnavailableError，
**不写门控产物目录**——比静默产出「未门控却自称门控」的目录安全；缓存不写（可重试）。

幂等：核验响应缓存于输出目录 verifier-gate-cache.json（键 = prompt 版本 + 模型 +
样本条目 + 转写哈希），重复运行零模型调用、产物逐字节一致；对既有门控输出（同源
run 的 verify-gate.json 标记）可重做，异己目录拒绝覆盖。

产物（落输出目录）：

  run.json               清单：run_id 换为门控目录名 + verify_gate 元数据块
  <sample_id>.json       门控后的逐样本产物（draft 变换 + contract/fabrication_check/
                         anchor_stats 按门控后初稿重算 + verify_gate 判定块）
  verify-gate.json       门控汇总：规则常量 / 核验器状态（JSON 键 judge_status，语义
                         见上「术语约定」）/ 计数 / 逐字段判定与理由
  verify-gate.md         人工过目：判定明细表与源 run fabrication_check（编造核对
                         清单）同一组非空字段行对照 + 降 null 清单（误杀审计）
  verifier-gate-cache.json  核验缓存（幂等载体）

数据边界（ADR-0009）：核验 prompt 常量部分（rubric/字段口径/schema）零数据集原文；
prompt 引用的转写与字段文本是运行时数据。测试全用 mock 传输，不打真模型。
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from app.extraction import DRAFT_FIELD_KEYS
from app.extractor_factory import DEFAULT_BASE_URL, DEFAULT_MODEL
from evals import _judge_client
from evals._judge_client import (
    ChatCallable,
    cache_key,
    call_with_retry,
    default_transport,
    field_text,
    pad_prompt,
    parse_fields_response,
)
from evals.output import dump_json, md_cell
from evals.run import FIELD_LABELS, build_fabrication_check, check_contract
# 崩溃谷规避复用共享底座的常量与填充（不重造）：Ollama 0.35.0 + qwen3.6:35b-a3b
# 对总长 2600–4200 字符的 prompt 确定性 CUDA 崩溃，不足下限时用无操作指令行确定性
# 填充，见 evals._judge_client.PROMPT_CHAR_FLOOR 注释（唯一源，与判定层
# score_semantic 共享；其别名 JUDGE_PROMPT_CHAR_FLOOR/_JUDGE_PAD_LINE 为既有文档
# 锚点）；服务端修复后两处一并移除。
PROMPT_CHAR_FLOOR = _judge_client.PROMPT_CHAR_FLOOR
_PAD_LINE = _judge_client.PAD_LINE

logger = logging.getLogger(__name__)

#: 核验 prompt 版本：rubric/字段口径变更必须递增（缓存键与产物溯源都引用它）。
#: verify-v2（2026-10-03）：verify-v1 在 20 条 A/B 上三处系统性误杀——诊断要求
#: 「明确确诊结论」而拒绝医生的印象性表述（14 个诊断字段被降 null）、主诉把持续
#: 时间/发作次数当「细节性数值」判归属错位、既往史否认一般健康背景属既往史口径；
#: v2 以「归纳容忍」规则与字段口径修正对齐抽取引擎 rubric，详见
#: docs/research/verify-gate-ab-2026-10-03.md。
VERIFIER_PROMPT_VERSION = "verify-v2"

#: 核验器默认模型：与抽取模型解耦的独立配置（默认 35B 验证上限，可切 8B 复测）。
DEFAULT_VERIFIER_MODEL = DEFAULT_MODEL

#: 单次核验调用超时（秒）与总尝试次数（首次 + 失败重试一次，再失败即中止）。
VERIFIER_TIMEOUT_S = 600.0
VERIFIER_ATTEMPTS = 2

VERIFIER_CACHE_FILENAME = "verifier-gate-cache.json"
GATE_JSON_FILENAME = "verify-gate.json"
GATE_MD_FILENAME = "verify-gate.md"

VERDICT_PASS = "通过"
VERDICT_FAIL = "不通过"
ACTION_KEPT = "kept"
ACTION_NULLED = "nulled"


class VerifierUnavailableError(RuntimeError):
    """核验器不可用：传输失败或响应不合法，重试一次后仍失败（门控中止，不落产物）。"""


# ---- 核验层 JSON Schema（Ollama structured output 的 format 参数） ----


def verifier_format_schema() -> dict:
    """单次核验调用的输出契约：fields 数组逐条给出锚点支撑/字段归属/理由。

    只用 Ollama format 已验证支持的关键字（同 judge_format_schema 的构造习惯）。
    """
    item = {
        "type": "object",
        "properties": {
            "field_key": {"type": "string", "enum": list(DRAFT_FIELD_KEYS)},
            "anchor_supported": {
                "type": "boolean",
                "description": "字段全部内容是否都有问诊转写依据（允许同义/归纳改写）",
            },
            "correct_field": {
                "type": "boolean",
                "description": "字段内容是否归属该字段的口径（放错字段为 false）",
            },
            "rationale": {
                "type": "string",
                "description": "核验理由（一句话；不通过时指出无支撑内容或归属应属哪个字段）",
            },
        },
        "required": ["field_key", "anchor_supported", "correct_field", "rationale"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"fields": {"type": "array", "items": item}},
        "required": ["fields"],
        "additionalProperties": False,
    }


# ---- 核验 prompt（常量部分，零数据集原文） ----

#: 八字段口径 = **抽取引擎 system prompt（app.ollama_extractor._build_system_prompt）
#: 的对齐修正版**，非逐字同源——三处刻意分歧（verify-v1 照搬抽取口径在 #29 A/B 上
#: 造成系统性误杀后修正，实测与决策见 docs/research/verify-gate-ab-2026-10-03.md §五）：
#: ① 既往史较抽取口径多纳「一般健康背景」（体质较弱/经常感冒等；抽取侧仅列基础
#:   疾病/慢性病史/手术史）；
#: ② 主诉明确把持续时间/发作次数与口语时间规范换算划归主诉口径（抽取侧仅
#:   「可含持续时间，不写具体数值与细节」）；
#: ③ 诊断不要求医生说出规范疾病名、印象性表述即为有依据（抽取侧要求用规范疾病名
#:   ——核验只验「转写有无依据、放没放对字段」，不验初稿是否规范病名）。
#: 分歧有意保留、不抽共享文本（核验与抽取的判定对象不同：一个判放没放对，一个判
#: 怎么写）；抽取侧互引见 _build_system_prompt 的字段口径注释。
_FIELD_SCOPE_DOC = (
    "1. 主诉：一句话点明主要症状；持续时间与发作次数（如「3 天」「一天三次」）"
    "属于主诉口径，不算细节性数值，口语时间表述的规范换算（如「这两天」→「2 天」）"
    "亦属主诉口径；缺少持续时间不构成归属错位。\n"
    "2. 现病史：本次疾病的发生发展过程：起病时间与诱因、主要症状及其变化、重要阴性"
    "表现、已做诊治经过、一般情况。\n"
    "3. 既往史：仅本次发病之前的基础疾病/慢性病史/手术史与一般健康背景（体质较弱、"
    "经常感冒等）；本次病程内的急性病史不属此字段。\n"
    "4. 过敏史：仅对话明确提到的药物/食物等过敏；未提及或否认过敏应为空。\n"
    "5. 查体：医生查体所得体征（听诊/查咽部等）；患者或家长口述的观察不属此字段"
    "（归现病史）。\n"
    "6. 辅助检查：对话中已做且给出结果的检验/检查；医生「建议再做」的属处理意见。\n"
    "7. 诊断：医生给出的最可能诊断/印象（含「考虑」「像是」「一般是」「可能是」等"
    "表述）即为有依据；不要求医生说出规范疾病名。\n"
    "8. 处理意见：医生交代的医嘱（用药、建议检查、就医提示）。"
)


def _verifier_system_prompt() -> str:
    schema_text = json.dumps(verifier_format_schema(), ensure_ascii=False, indent=2)
    return (
        "你是病历初稿字段核验器。给定医生-患者问诊转写与病历初稿的非空字段，"
        "逐字段核验以下两项，只依据给定材料判断，不引入外部医学知识：\n"
        "- 锚点支撑：字段全部内容是否都能在问诊转写中找到依据（允许同义改写与归纳"
        "改写；转写中不存在的症状/体征/数值/诊断/用药/检查等即无依据）。\n"
        "- 字段归属：字段内容是否归属该字段的口径；内容属于其他字段口径（放错字段）"
        "时为不通过。字段口径：\n" + _FIELD_SCOPE_DOC + "\n"
        "判定规则：\n"
        "- 两项均通过 → 该字段通过（anchor_supported 与 correct_field 均为 true）；"
        "任一不通过 → 该字段不通过。\n"
        "- 归纳容忍：初稿按抽取规范把医生口语表述归纳为规范书面语（如把「一般是上"
        "呼吸道感染」归纳为「上呼吸道感染」、把「经常感冒」归入既往史、把「这两天」"
        "换算为「2 天」）属正常抽取行为，应判有支撑；仅当转写中完全没有对应信息来源"
        "时才判无支撑。\n"
        "- 初稿随附的「提取锚点」是抽取引擎的自证，仅供参考；核验必须以全转写为准，"
        "不得仅因锚点存在就判有支撑。\n"
        "- rationale 用一句话给出核验理由（不通过时指出无支撑的具体内容，或内容应"
        "归属哪个字段）。\n"
        "每个传入字段恰好输出一条判定（fields 数组），输出严格遵守以下 JSON Schema：\n"
        + schema_text
    )


def _verifier_user_prompt(items: list[dict], segments: list[dict], system_len: int = 0) -> str:
    lines = ["【问诊转写】"]
    for seg in segments:
        lines.append(f"[{seg.get('id')}] {seg.get('speaker')}: {seg.get('text')}")
    lines += [
        "",
        "【待核验初稿字段】（核验以全转写为准；「提取锚点」为抽取引擎自证，仅供参考）",
    ]
    for idx, item in enumerate(items, 1):
        anchors = "".join(f"[{sid}]" for sid in item["anchor_segment_ids"]) or "（无）"
        lines.append(f"{idx}. {FIELD_LABELS[item['field_key']]}")
        lines.append(f"   初稿：{item['model_text']}")
        lines.append(f"   提取锚点：{anchors}")
    return pad_prompt("\n".join(lines), system_len)  # 崩溃谷填充（共享底座）


# ---- 核验层：可注入传输（SemanticJudge 同款模式；传输底座在 evals._judge_client） ----


def build_default_verifier(model: str, base_url: str, timeout_s: float) -> "FieldVerifier":
    """CLI 装配入口（测试经 monkeypatch 注入 mock 核验器）。"""
    return FieldVerifier(model=model, base_url=base_url, timeout_s=timeout_s)


def _validate_verifier_item(item: object, field_key: str) -> dict:
    """单条核验结果的防御式校验：键全、双维为布尔、理由为非空字符串。"""
    if not isinstance(item, dict):
        raise VerifierUnavailableError(f"字段 {field_key} 的核验条目不是对象：{item!r}")
    for dim in ("anchor_supported", "correct_field"):
        if not isinstance(item.get(dim), bool):
            raise VerifierUnavailableError(f"字段 {field_key} 的 {dim} 不是布尔值")
    rationale = item.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        raise VerifierUnavailableError(f"字段 {field_key} 缺核验理由")
    return item


class FieldVerifier:
    """核验层：单次调用覆盖一个样本的全部非空字段（可注入传输，与抽取模型解耦）。"""

    def __init__(
        self,
        model: str = DEFAULT_VERIFIER_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        transport: ChatCallable | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.transport = transport
        self._timeout_s = timeout_s
        self.call_count = 0

    def verify_sample(self, items: list[dict], segments: list[dict]) -> dict[str, dict]:
        """一次核验调用 → {field_key: 核验条目}（请求的字段键必须恰好各有一条）。

        请求外的未知条目忽略；缺条目/重复条目/形态不合法抛 VerifierUnavailableError
        （由上层重试，再失败中止整批）。
        """
        if not items:
            return {}
        if self.transport is None:
            self.transport = default_transport(
                self.base_url, self._timeout_s or VERIFIER_TIMEOUT_S
            )
        system_prompt = _verifier_system_prompt()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": _verifier_user_prompt(items, segments, len(system_prompt)),
                },
            ],
            "format": verifier_format_schema(),
            "options": {"temperature": 0},
            # think=False 关思考提速。**与 ADR-0006 附注相左，按核验场景证据维持**
            # （对照与证据同 score_semantic 判定层的 ADR 冲突注）：附注告诫的是
            # 抽取场景的 think=False+format 组合风险；核验场景证据面不同——#19
            # （qwen3:8b）2/2 安全 + 本门控 verify-v1/verify-v2 两臂 35B 核验
            # （各 20 样本批）零 format 破坏。Ollama 升级后若核验输出解析失败率
            # 抬头，按该注重开组合决策。
            "think": False,
        }
        self.call_count += 1
        response = self.transport(**kwargs)
        return self._parse_response(response, [item["field_key"] for item in items])

    @staticmethod
    def _parse_response(response: Any, expected_keys: list[str]) -> dict[str, dict]:
        # 信封解析（消息口吻「核验层/核验条目」）走共享底座；逐条防御式校验
        # （双维布尔/理由非空）是核验层特有，留在本模块。
        return parse_fields_response(
            response, expected_keys,
            layer="核验层", entry_label="核验条目",
            error=VerifierUnavailableError, validate_item=_validate_verifier_item,
        )


# ---- 核验条目派生与缓存 ----


def build_verifier_items(product: dict) -> list[dict]:
    """逐样本产物 → 核验条目列表（全部「模型非空」字段，核验器对 gold 不可见）。"""
    draft = product.get("draft") or {}
    items: list[dict] = []
    for field_key in DRAFT_FIELD_KEYS:
        raw = draft.get(field_key)
        text = field_text(raw)
        if text is None:
            continue
        items.append({
            "field_key": field_key,
            "model_text": text,
            "anchor_segment_ids": list(raw.get("anchor_segment_ids") or []),
        })
    return items


# 样本级缓存键与重试骨架走共享底座 evals._judge_client（键值/语义与抽离前逐字节
# 一致：cache_key 以 VERIFIER_PROMPT_VERSION 参与；失败重试一次再失败由上层中止）。


def _verify_with_retry(
    verifier: FieldVerifier, items: list[dict], segments: list[dict]
) -> dict[str, dict]:
    return call_with_retry(
        lambda: verifier.verify_sample(items, segments),
        attempts=VERIFIER_ATTEMPTS,
        on_error=lambda exc: logger.warning("核验调用失败（将重试）：%s", exc),
    )


# ---- 门控主流程：读源 run → 判定 → 写门控新 run 目录 ----


def _load_products(source_dir: Path, manifest: dict) -> list[dict]:
    return [
        json.loads((source_dir / entry["result_file"]).read_text(encoding="utf-8"))
        for entry in manifest.get("samples", [])
    ]


def _apply_gate(product: dict, judgments: dict[str, dict], gate_meta: dict) -> tuple[dict, list[dict]]:
    """单样本门控：不过关字段降 null、派生块重算、verify_gate 判定块落产物。

    返回 (门控后产物, 逐字段判定行)；judgments 为空（无非空字段/非 draft_ready）时
    产物除 run_id 与 verify_gate 块外逐字节原样（失败样本的 draft/contract 等不动）。
    """
    draft = product.get("draft") or {}
    gated_draft: dict = {}
    field_rows: list[dict] = []
    for field_key in DRAFT_FIELD_KEYS:
        raw = draft.get(field_key)
        if field_text(raw) is None:
            gated_draft[field_key] = raw  # null/形态异常原样（不在核验范围）
            continue
        item = judgments.get(field_key)
        if item is None:  # 理论不可达（判定覆盖全部非空字段），防御式保留
            gated_draft[field_key] = raw
            continue
        supported, correct = item["anchor_supported"], item["correct_field"]
        passed = supported and correct
        gated_draft[field_key] = raw if passed else None  # 降 null = 「对话未提及」
        field_rows.append({
            "field_key": field_key,
            "field_label": FIELD_LABELS[field_key],
            "model_text": field_text(raw) or "",
            "anchor_segment_ids": list(raw.get("anchor_segment_ids") or []),
            "anchor_supported": supported,
            "correct_field": correct,
            "verdict": VERDICT_PASS if passed else VERDICT_FAIL,
            "action": ACTION_KEPT if passed else ACTION_NULLED,
            "rationale": item["rationale"],
        })

    gated = dict(product)
    gated["run_id"] = gate_meta["run_id"]
    gated["verify_gate"] = {
        "source_run_id": gate_meta["source_run_id"],
        "judge_model": gate_meta["judge_model"],
        "prompt_version": VERIFIER_PROMPT_VERSION,
        "judged": bool(field_rows),
        "fields": field_rows,
    }
    if not field_rows:
        return gated, field_rows  # 无非空字段：初稿与派生块原样复制

    gated["draft"] = gated_draft
    segments = product.get("segments") or []
    gated["contract"] = check_contract(gated_draft, segments) if segments else None
    gated["fabrication_check"] = (
        build_fabrication_check(gated_draft, segments) if segments else []
    )
    stats = dict(product.get("anchor_stats") or {})
    stats.update({
        "segment_count": len(segments),
        "nonempty_field_count": sum(1 for v in gated_draft.values() if v is not None),
        "null_field_count": sum(1 for v in gated_draft.values() if v is None),
    })
    gated["anchor_stats"] = stats
    return gated, field_rows


def gate_run(
    source_dir: Path,
    *,
    out_dir: Path | None = None,
    verifier: FieldVerifier,
    refresh: bool = False,
) -> dict:
    """读源 run 目录 → 核验 → 门控产物写新 run 目录，返回门控载荷（确定性落盘）。

    源目录逐字节不动；输出目录默认 <源目录名>-gated，已存在时须为本源 run 的既有
    门控产物（verify-gate.json 标记匹配）才允许重做，异己目录/指向源目录均拒绝。
    核验失败（重试一次后）抛 VerifierUnavailableError，不写任何产物。
    """
    source_dir = Path(source_dir).resolve()
    manifest_path = source_dir / "run.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"run 目录缺少 run.json：{source_dir}（应指向 evals.run 产出的 run 目录）"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir = Path(out_dir) if out_dir is not None \
        else source_dir.parent / f"{source_dir.name}-gated"
    if out_dir.resolve() == source_dir:
        raise ValueError(f"门控输出目录不得指向源 run 目录（原地改源产物是红线）：{out_dir}")
    _check_out_dir_reusable(out_dir, manifest, source_dir)

    cache_path = out_dir / VERIFIER_CACHE_FILENAME
    cached_entries = _load_cache(cache_path, refresh)
    products = _load_products(source_dir, manifest)

    # 核验阶段（不落盘）：逐样本单次调用覆盖全部非空字段
    judged: dict[str, dict[str, dict]] = {}
    cache_out: dict[str, dict] = {}
    for product in products:
        items = build_verifier_items(product)
        if not items:
            continue
        sample_id = product["sample_id"]
        key = cache_key(VERIFIER_PROMPT_VERSION, verifier.model, sample_id, items,
                        product.get("segments") or [])
        hit = cached_entries.get(sample_id)
        if isinstance(hit, dict) and hit.get("key") == key:
            judged[sample_id] = hit["response"]
            cache_out[sample_id] = hit
            continue
        try:
            response = _verify_with_retry(verifier, items, product.get("segments") or [])
        except Exception as exc:
            raise VerifierUnavailableError(
                f"核验器不可用（已重试一次，门控中止、未写产物）：{exc}"
            ) from exc
        judged[sample_id] = response
        cache_out[sample_id] = {"key": key, "response": response}

    # 写阶段：全新门控目录（重做时先整体移除既有门控产物——已验证是本源的门控输出）
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    gate_meta = {
        "run_id": out_dir.name,
        "source_run_id": manifest["run_id"],
        # judge_model 为历史键名（语义=核验器模型）：键名稳定以维持既有门控产物
        # 可比性，见模块 docstring「术语约定」；落逐样本 JSON 的 verify_gate 块与
        # run.json/verify-gate.json 同名同义。
        "judge_model": verifier.model,
    }
    entries = []
    sample_rows = []
    counts = {
        "sample_count": len(products),
        "judged_sample_count": 0,
        "nonempty_entry_count": 0,
        "kept_count": 0,
        "nulled_count": 0,
        "nulled_by_dimension": {
            "anchor_unsupported_only": 0, "wrong_field_only": 0, "both": 0,
        },
    }
    for product in products:
        sample_id = product["sample_id"]
        gated, field_rows = _apply_gate(product, judged.get(sample_id, {}), gate_meta)
        dump_json(out_dir / f"{sample_id}.json", gated)
        contract = gated.get("contract")
        entries.append({
            "sample_id": sample_id,
            "status": gated["status"],
            "contract_valid": bool(contract["valid"]) if contract else None,
            "result_file": f"{sample_id}.json",
            "pdf_file": None,  # 门控目录不含 PDF（首样本导出记录保留在产物内原样）
        })
        fc_rows = len(product.get("fabrication_check") or [])
        nulled = sum(1 for row in field_rows if row["action"] == ACTION_NULLED)
        kept = sum(1 for row in field_rows if row["action"] == ACTION_KEPT)
        sample_rows.append({
            "sample_id": sample_id,
            "disease": product.get("disease"),
            "status": gated["status"],
            "judged": bool(field_rows),
            "fields": field_rows,
            "cross_reference": {
                "source_fabrication_check_rows": fc_rows,
                "nulled_rows": nulled,
                "kept_rows": kept,
            },
        })
        if field_rows:
            counts["judged_sample_count"] += 1
            counts["nonempty_entry_count"] += len(field_rows)
            counts["kept_count"] += kept
            counts["nulled_count"] += nulled
            for row in field_rows:
                if row["action"] != ACTION_NULLED:
                    continue
                dims = counts["nulled_by_dimension"]
                if not row["anchor_supported"] and not row["correct_field"]:
                    dims["both"] += 1
                elif not row["anchor_supported"]:
                    dims["anchor_unsupported_only"] += 1
                else:
                    dims["wrong_field_only"] += 1

    manifest_out = dict(manifest)
    manifest_out["run_id"] = out_dir.name
    manifest_out["samples"] = entries
    manifest_out["verify_gate"] = {  # judge_model 语义=核验器模型（键名稳定，见模块 docstring）
        "source_run_id": manifest["run_id"],
        "source_dir": str(source_dir),
        "judge_model": verifier.model,
        "prompt_version": VERIFIER_PROMPT_VERSION,
        "counts": dict(counts),
    }
    dump_json(out_dir / "run.json", manifest_out)

    judged_field_count = sum(len(rows) for rows in judged.values())
    payload = {
        "source_run_id": manifest["run_id"],
        "gated_run_id": out_dir.name,
        "source_dir": str(source_dir),
        "rules": _rules_doc(),
        "judge_status": {
            "available": True,
            "reason": None,
            "model": verifier.model,
            "base_url": verifier.base_url,
            "prompt_version": VERIFIER_PROMPT_VERSION,
            "judged_sample_count": counts["judged_sample_count"],
            "judged_field_count": judged_field_count,
        },
        "counts": counts,
        "samples": sample_rows,
    }
    dump_json(out_dir / GATE_JSON_FILENAME, payload)
    (out_dir / GATE_MD_FILENAME).write_text(render_gate_markdown(payload), encoding="utf-8")
    dump_json(cache_path, {
        "prompt_version": VERIFIER_PROMPT_VERSION,
        "entries": cache_out,
    })
    return payload


def _check_out_dir_reusable(out_dir: Path, manifest: dict, source_dir: Path) -> None:
    """输出目录防护：异己已存在目录拒绝；本源 run 的既有门控产物允许重做。"""
    if not out_dir.exists():
        return
    marker = out_dir / GATE_JSON_FILENAME
    prior = None
    if marker.is_file():
        try:
            prior = json.loads(marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prior = None
    if not (
        isinstance(prior, dict)
        and prior.get("source_run_id") == manifest["run_id"]
        and prior.get("source_dir") == str(source_dir)
    ):
        raise FileExistsError(
            f"门控输出目录已存在且不是源 run {manifest['run_id']} 的门控产物：{out_dir}"
        )


def _load_cache(cache_path: Path, refresh: bool) -> dict[str, dict]:
    if refresh or not cache_path.is_file():
        return {}
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    if isinstance(cache, dict) and cache.get("prompt_version") == VERIFIER_PROMPT_VERSION \
            and isinstance(cache.get("entries"), dict):
        return cache["entries"]
    return {}


def _rules_doc() -> dict:
    """门控规则常量（与核验 prompt 同源落盘，报告与 JSON 可追溯）。"""
    return {
        "prompt_version": VERIFIER_PROMPT_VERSION,
        "think": False,
        "temperature": 0,
        "dimensions": {
            "anchor_supported": (
                "字段全部内容是否都能在问诊转写中找到依据（允许同义/归纳改写；"
                "转写不存在的内容即无依据；提取锚点是抽取引擎自证，仅供参考）"
            ),
            "correct_field": (
                "字段内容是否归属该字段的口径（口径为抽取引擎 system prompt 的对齐"
                "修正版，三处刻意分歧：既往史纳入一般健康背景、主诉的持续时间/发作"
                "次数与口语时间换算划归主诉、诊断不要求规范疾病名——见 "
                "evals/verify_gate.py _FIELD_SCOPE_DOC 注释；放错字段=不通过）"
            ),
        },
        "pass_rule": (
            "两项均通过才保留；任一不通过 → 字段降 null（对话未提及）并计数，"
            "draft_ready 不受阻塞"
        ),
        "field_scope": {
            key: FIELD_LABELS[key] for key in DRAFT_FIELD_KEYS
        },
        "prompt_padding": (
            f"服务端 bug 规避复用 #27：prompt 总长不足 {PROMPT_CHAR_FLOOR} 字符时以"
            "无操作指令行确定性填充（Ollama 0.35.0 + qwen3.6:35b-a3b 崩溃谷，"
            "见 evals.score_semantic.JUDGE_PROMPT_CHAR_FLOOR；服务端修复后移除）"
        ),
    }


# ---- 人工过目表格（markdown） ----


def render_gate_markdown(payload: dict) -> str:
    """门控报告：汇总 + 判定明细（与源 fabrication_check 同一组行对照）+ 降 null 清单。"""
    counts = payload["counts"]
    status = payload["judge_status"]
    dims = counts["nulled_by_dimension"]
    lines: list[str] = [
        f"# 逐字段核验门 — {payload['gated_run_id']}",
        "",
        f"- 源 run：`{payload['source_run_id']}`（{payload['source_dir']}）",
        f"- 核验器：模型 {status['model']}（prompt {status['prompt_version']}，"
        "think=false、temperature=0、JSON Schema 约束输出，核验器与抽取模型解耦）",
        f"- 样本：共 {counts['sample_count']} 条，判定 {counts['judged_sample_count']} 条"
        f"（{counts['nonempty_entry_count']} 个非空字段条目）",
        "",
        "## 一、门控汇总",
        "",
        "| 非空字段条目 | 保留 | 降 null | 锚点无支撑 | 归属错位 | 双重不通过 |",
        "|---|---|---|---|---|---|",
        f"| {counts['nonempty_entry_count']} | {counts['kept_count']} "
        f"| {counts['nulled_count']} | {dims['anchor_unsupported_only']} "
        f"| {dims['wrong_field_only']} | {dims['both']} |",
        "",
        "- 失置规则：" + payload["rules"]["pass_rule"],
        "- " + payload["rules"]["prompt_padding"],
        "",
        "## 二、判定明细（与源 run fabrication_check 编造核对清单同一组非空字段行对照）",
        "",
        "本表行 = 源 run 逐样本 JSON 的 fabrication_check 行（非空字段 + 锚点分段原文，"
        "人工判读用）；锚点分段原文与「医生判定（待复核）」列见源 run 的 report.md。门控"
        "判定为自动判定，人工判读列保留推翻权。",
        "",
        "| 样本 | 字段 | 初稿文本 | 提取锚点 | 锚点支撑 | 字段归属 | 门控判定 | 处置 | 理由 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for sample in payload["samples"]:
        for row in sample["fields"]:
            anchors = "".join(f"[{sid}]" for sid in row["anchor_segment_ids"]) or "（无）"
            lines.append(
                f"| {sample['sample_id']} | {row['field_label']} "
                f"| {md_cell(row['model_text'])} | {anchors} "
                f"| {'是' if row['anchor_supported'] else '否'} "
                f"| {'是' if row['correct_field'] else '否'} | {row['verdict']} "
                f"| {row['action']} | {md_cell(row['rationale'])} |"
            )
    if not any(sample["fields"] for sample in payload["samples"]):
        lines.append("| （无非空字段） | | | | | | | | |")
    lines += [
        "",
        "## 三、降 null 清单（误杀审计：原文保留于此）",
        "",
        "| 样本 | 字段 | 原文 | 锚点支撑 | 字段归属 | 理由 |",
        "|---|---|---|---|---|---|",
    ]
    nulled_rows = [
        (sample, row)
        for sample in payload["samples"]
        for row in sample["fields"]
        if row["action"] == ACTION_NULLED
    ]
    if nulled_rows:
        for sample, row in nulled_rows:
            lines.append(
                f"| {sample['sample_id']} | {row['field_label']} "
                f"| {md_cell(row['model_text'])} "
                f"| {'是' if row['anchor_supported'] else '否'} "
                f"| {'是' if row['correct_field'] else '否'} | {md_cell(row['rationale'])} |"
            )
    else:
        lines.append("| （无） | | | | | |")
    lines.append("")
    return "\n".join(lines)


# ---- CLI ----


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.verify_gate",
        description="逐字段核验门：对 run 目录后处理，不过关字段降 null 并计数，"
        "门控产物写新 run 目录（源目录不动）",
    )
    parser.add_argument("run_dir", type=Path, help="源 run 目录（含 run.json 与逐样本 JSON）")
    parser.add_argument("--out", type=Path, default=None,
                        help="门控输出目录（默认 <源目录名>-gated）")
    parser.add_argument("--model", default=DEFAULT_VERIFIER_MODEL,
                        help=f"核验器模型（默认 {DEFAULT_VERIFIER_MODEL}，与抽取模型解耦）")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Ollama 服务地址（默认本机回环隧道）")
    parser.add_argument("--timeout", type=float, default=VERIFIER_TIMEOUT_S,
                        help="单次核验调用超时秒数")
    parser.add_argument("--refresh", action="store_true",
                        help="忽略核验缓存重新核验（默认命中缓存零调用）")
    args = parser.parse_args(argv)

    verifier = build_default_verifier(args.model, args.base_url, args.timeout)
    try:
        payload = gate_run(args.run_dir, out_dir=args.out, verifier=verifier,
                           refresh=args.refresh)
    except FileNotFoundError as exc:
        parser.error(str(exc))  # 打印用法与中文提示，退出码 2
    except VerifierUnavailableError as exc:
        print(f"核验门失败：{exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    out_dir = args.out if args.out is not None \
        else Path(args.run_dir).resolve().parent / f"{Path(args.run_dir).resolve().name}-gated"
    counts = payload["counts"]
    dims = counts["nulled_by_dimension"]
    print(
        f"核验门完成：{payload['source_run_id']} → {payload['gated_run_id']}"
        f"（核验器模型 {payload['judge_status']['model']}，prompt {VERIFIER_PROMPT_VERSION}）"
    )
    print(
        f"核验 {counts['judged_sample_count']} 条样本 / {counts['nonempty_entry_count']} 个"
        f"非空字段：保留 {counts['kept_count']}、降 null {counts['nulled_count']}"
        f"（锚点无支撑 {dims['anchor_unsupported_only'] + dims['both']}、"
        f"归属错位 {dims['wrong_field_only'] + dims['both']}，双重 "
        f"{dims['both']}）；draft_ready 不受阻塞"
    )
    print(f"产物：{out_dir / GATE_JSON_FILENAME} 与 {out_dir / GATE_MD_FILENAME}")


if __name__ == "__main__":
    main()
