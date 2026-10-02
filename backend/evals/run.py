"""评测 harness：对剧本目录全量跑批（进程内 TestClient 走产品真实状态机）。

用法（在 backend/ 目录）：

    .venv/bin/python -m evals.run                                  # 假件模式（默认，自测用）
    .venv/bin/python -m evals.run --impl ollama \\
        --model qwen3.6:35b-a3b --base-url http://127.0.0.1:11434  # 真实抽取（T5 换模型名跑两批）
    .venv/bin/python -m evals.run --limit 2                        # 只跑前 2 条（冒烟）

每样本流程：上传占位 wav →（剧本转写器）转写 →（注入的 Extractor，默认假件、
可选 Ollama 真件）抽取 → draft_ready；契约校验（schema/锚点/null 语义）+
编造核对清单（非空字段文本与其锚点分段原文并排）落盘。首条样本继续走产品
编辑定稿链路：PUT 编辑工作副本 → finalize → GET export.pdf 存入 run 目录。

产物目录（gitignored 的 data/runs/<run_id>/）：
  report.md          报告骨架：契约校验汇总表、编造核对清单表（待医生复核列）、
                     think/format 结论占位、35B/8B 对照占位、耗时统计
  run.json           运行清单：run_id/impl/model/base_url/样本表（T4 离线重算入口）
  <sample_id>.json   逐样本产物（格式见下）
  <sample_id>.pdf    首条样本的定稿导出
  eval.db / audio/   本次跑批的数据库与占位音频（调试用，非交付物）

逐样本 JSON 格式（T4 离线重算评分的输入；durations_ms 为 float 毫秒）：
  sample_id / source_id / disease   样本标识（与 scripts/<sample_id>.json 同源）
  run_id / impl / model / base_url  本次运行的抽取配置（35B/8B 对照按此分组）
  consultation_id                   进程内问诊 ID（溯源用）
  status                            draft_ready | failed | timeout | upload_failed
  error                             失败时的中文错误消息，成功为 null
  durations_ms                      {upload_to_draft_ready, extractor_call|null}
  segments                          转写分段全量 [{id, speaker, start_ms, end_ms, text}]
  draft                             初稿 8 字段 {字段键: null|{text, anchor_segment_ids}}，
                                    失败为 null；与 gold 对齐重算评分即用此字段
  contract                          {schema, anchors, null_semantics} 三项各 {ok, errors}
                                    + 汇总 valid；失败为 null
  anchor_stats                      {segment_count, nonempty_field_count, null_field_count,
                                    extractor_removed_anchor_id_count|null,
                                    extractor_dropped_anchor_field_count|null}
                                    （后两项为 OllamaExtractor 锚点剔除计数的本样本增量）
  fabrication_check                 编造核对清单：仅非空字段
                                    [{field_key, field_label, text,
                                      anchor_segments: [{segment_id, speaker, text}]}]——
                                    锚点即依据定位，人工判"有依据/无依据"，不做自动语义判定
  fewshot                           仅 --fewshot 臂运行时存在：本样本注入的样例来源
                                    {example_ids, diseases, scores, k, query_segment_count,
                                    injected}（只记样例 ID 与统计量，ADR-0009：不复制
                                    样例原文；抽取未发生时为 null）
  gold                              gold 副本的 report（六字段），缺 gold 文件时为 null
  first_sample_walk                 仅首条样本：{edited_field_key, edited_field_label,
                                    edited_text, finalized, diff, pdf_file, pdf_size_bytes}
                                    （编辑→定稿→导出链路记录），其余样本为 null
"""

from __future__ import annotations

import argparse
import io
import json
import os
import time
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol

from fastapi.testclient import TestClient

from app.config import AppConfig
from app.contracts import draft_field_labels, draft_validation_errors
from app.extraction import DRAFT_FIELD_KEYS, Extractor, TranscriptSegmentWithId
from app.extractor_factory import DEFAULT_BASE_URL, DEFAULT_MODEL, build_extractor
from evals.eval_app import create_eval_app
from evals.output import dump_json, md_cell, sanitize_tag

#: 字段中文名：契约 schema description 的派生视图（ADR-0008 唯一源，
#: 经 app.contracts.draft_field_labels 取，不手抄 pdf_export 的旧映射）。
FIELD_LABELS = draft_field_labels()

#: 终态集合：draft_ready（初稿就绪）或 failed（转写/抽取任一环节失败）。
_TERMINAL_STATUSES = frozenset({"draft_ready", "failed"})


@dataclass(frozen=True)
class RunMeta:
    """一次跑批的标识与抽取配置（写入 run.json 与逐样本产物）。"""

    run_id: str
    impl: str  # fake | ollama
    model: str | None
    base_url: str | None


class TimingExtractor:
    """Extractor 装饰器：记录最近一次抽取调用的耗时（毫秒）。

    未定义的属性转发内层实现（OllamaExtractor 的锚点剔除计数器由此读取）。
    """

    def __init__(self, inner: Extractor) -> None:
        self.inner = inner
        self.last_call_ms: float | None = None

    def extract(self, segments: list[TranscriptSegmentWithId]):
        start = time.perf_counter()
        try:
            return self.inner.extract(segments)
        finally:
            self.last_call_ms = round((time.perf_counter() - start) * 1000, 1)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class FewShotMonitor(Protocol):
    """--fewshot 臂的运行时监控接口（#28 FewShotTransport 结构化实现）。

    run 侧只依赖此协议而不 import evals.fewshot（延迟导入约束：非臂运行
    零成本），替代原 ``fewshot: object | None`` 弱类型注解。run_sample 逐样本
    调 reset()（样本边界）与 snapshot()（样例来源落 product["fewshot"]，
    未注入为 None）；run_batch 调 describe()（manifest 的臂配置溯源节）。
    """

    def reset(self) -> None: ...
    def snapshot(self) -> dict | None: ...
    def describe(self) -> dict: ...


def placeholder_wav_bytes() -> bytes:
    """最小但合法的单声道 wav 占位音频（过产品魔数校验：RIFF....WAVE）。"""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 100)
    return buf.getvalue()


def _counter_snapshot(extractor: object) -> dict[str, int] | None:
    """读 OllamaExtractor 的锚点剔除计数器；非真件（无该属性）返回 None。"""
    if not hasattr(extractor, "dropped_anchor_field_count"):
        return None
    return {
        "extractor_dropped_anchor_field_count": int(getattr(extractor, "dropped_anchor_field_count")),
        "extractor_removed_anchor_id_count": int(getattr(extractor, "removed_anchor_id_count")),
    }


def check_contract(draft_payload: dict, segments: list[dict]) -> dict:
    """契约校验明细：schema（draft.schema.json）/ 锚点真实性 / null 语义三项。"""
    schema_errors = draft_validation_errors(draft_payload)

    known_ids = {seg["id"] for seg in segments}
    anchor_errors: list[str] = []
    for key, value in draft_payload.items():
        if value is None:
            continue
        missing = [sid for sid in value["anchor_segment_ids"] if sid not in known_ids]
        if missing:
            anchor_errors.append(f"{key}: 锚点指向不存在的转写分段 {sorted(missing)}")

    null_errors: list[str] = []
    if set(draft_payload) != set(DRAFT_FIELD_KEYS):
        null_errors.append(
            f"字段键不完整（应恒为 8 键）：{sorted(set(DRAFT_FIELD_KEYS) ^ set(draft_payload))}"
        )
    else:
        for key, value in draft_payload.items():
            if value is not None and (not value.get("text") or not value.get("anchor_segment_ids")):
                null_errors.append(f"{key}: 非空字段必须带非空 text 与至少一个锚点")

    return {
        "schema": {"ok": not schema_errors, "errors": schema_errors},
        "anchors": {"ok": not anchor_errors, "errors": anchor_errors},
        "null_semantics": {"ok": not null_errors, "errors": null_errors},
        "valid": not (schema_errors or anchor_errors or null_errors),
    }


def build_fabrication_check(draft_payload: dict, segments: list[dict]) -> list[dict]:
    """编造核对清单：每个非空字段与其锚点分段原文并排（供人工判读，无自动判定）。"""
    by_id = {seg["id"]: seg for seg in segments}
    rows: list[dict] = []
    for key in DRAFT_FIELD_KEYS:
        value = draft_payload.get(key)
        if value is None:
            continue
        rows.append(
            {
                "field_key": key,
                "field_label": FIELD_LABELS[key],
                "text": value["text"],
                "anchor_segments": [
                    {
                        "segment_id": sid,
                        "speaker": by_id[sid]["speaker"],
                        "text": by_id[sid]["text"],
                    }
                    for sid in value["anchor_segment_ids"]
                    if sid in by_id
                ],
            }
        )
    return rows


def _poll_terminal(
    client: TestClient, consultation_id: str, *, interval_s: float, timeout_s: float
) -> tuple[dict, bool]:
    """轮询问诊详情到终态；返回 (详情, 是否到达终态)。"""
    deadline = time.monotonic() + timeout_s
    detail = client.get(f"/api/consultations/{consultation_id}").json()
    while detail["status"] not in _TERMINAL_STATUSES:
        if time.monotonic() >= deadline:
            return detail, False
        time.sleep(interval_s)
        detail = client.get(f"/api/consultations/{consultation_id}").json()
    return detail, True


def run_sample(
    client: TestClient,
    script_path: Path,
    *,
    run_meta: RunMeta,
    gold_dir: Path | None = None,
    timing: TimingExtractor | None = None,
    poll_interval_s: float = 0.05,
    poll_timeout_s: float = 600.0,
    fewshot: FewShotMonitor | None = None,
) -> dict:
    """单样本跑批：上传占位音频 → 状态机到 draft_ready → 组装结构化产物。

    任何环节失败都不抛异常：失败信息记入 status/error，跑批可继续。
    fewshot 传入 --fewshot 臂的监控器（FewShotTransport，见 FewShotMonitor
    协议）时：上传前 reset（逐样本边界），终态后把 snapshot（本样本注入的
    样例 ID 与统计）落 product["fewshot"]。
    """
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    sample_id = script.get("id") or Path(script_path).stem
    started = time.perf_counter()
    if timing is not None:
        # 逐样本重置耗时记录：本样本未及抽取时不得沿用上一样本的旧值
        timing.last_call_ms = None
    if fewshot is not None:
        fewshot.reset()
    counters_before = _counter_snapshot(timing) if timing is not None else None
    product: dict = {
        "sample_id": sample_id,
        "source_id": script.get("source_id"),
        "disease": script.get("disease"),
        "run_id": run_meta.run_id,
        "impl": run_meta.impl,
        "model": run_meta.model,
        "base_url": run_meta.base_url,
        "consultation_id": None,
        "status": None,
        "error": None,
        "durations_ms": {},
        "segments": [],
        "draft": None,
        "contract": None,
        "anchor_stats": None,
        "fabrication_check": [],
        "gold": _load_gold(gold_dir, sample_id),
        "first_sample_walk": None,
    }
    if fewshot is not None:
        product["fewshot"] = None  # 臂运行恒有该键；抽取未发生（上传失败等）保持 null

    upload = client.post(
        "/api/consultations",
        files={"file": (f"{sample_id}.wav", placeholder_wav_bytes(), "audio/wav")},
    )
    if upload.status_code != 201:
        product["status"] = "upload_failed"
        product["error"] = f"上传失败 HTTP {upload.status_code}：{upload.text[:200]}"
        return product
    consultation_id = upload.json()["id"]
    product["consultation_id"] = consultation_id

    detail, reached = _poll_terminal(
        client,
        consultation_id,
        interval_s=poll_interval_s,
        timeout_s=poll_timeout_s,
    )
    product["durations_ms"]["upload_to_draft_ready"] = round(
        (time.perf_counter() - started) * 1000, 1
    )
    if timing is not None and timing.last_call_ms is not None:
        product["durations_ms"]["extractor_call"] = timing.last_call_ms
    if fewshot is not None:
        product["fewshot"] = fewshot.snapshot()  # 本样本注入的样例 ID 与统计
    if not reached:
        product["status"] = "timeout"
        product["error"] = f"等待终态超时（{poll_timeout_s}s），最后状态为 {detail['status']}"
        return product

    product["status"] = detail["status"]
    product["segments"] = [
        {
            "id": seg["id"],
            "speaker": seg["speaker"],
            "start_ms": seg["start_ms"],
            "end_ms": seg["end_ms"],
            "text": seg["text"],
        }
        for seg in detail["segments"]
    ]
    if detail["status"] != "draft_ready":
        product["error"] = detail.get("error_message")
        return product

    draft = detail["draft"]
    product["draft"] = draft
    product["contract"] = check_contract(draft, product["segments"])
    product["fabrication_check"] = build_fabrication_check(draft, product["segments"])
    stats: dict = {
        "segment_count": len(product["segments"]),
        "nonempty_field_count": sum(1 for value in draft.values() if value is not None),
        "null_field_count": sum(1 for value in draft.values() if value is None),
    }
    counters_after = _counter_snapshot(timing) if timing is not None else None
    if counters_before is not None and counters_after is not None:
        stats.update({key: after - counters_before[key] for key, after in counters_after.items()})
    product["anchor_stats"] = stats
    return product


def _load_gold(gold_dir: Path | None, sample_id: str) -> dict | None:
    """gold 副本（六字段 report）；目录或文件缺失返回 None，不阻断跑批。"""
    if gold_dir is None:
        return None
    gold_path = Path(gold_dir) / f"{sample_id}.json"
    if not gold_path.is_file():
        return None
    return json.loads(gold_path.read_text(encoding="utf-8"))


#: 首样本编辑用的手填文本：模拟医生补填「对话未提及」字段（产品既有路径）。
MANUAL_FILL_TEXT = "（评测手填）对话未提及，医生复核时补填"


def walk_first_sample(client: TestClient, product: dict, run_dir: Path) -> dict:
    """首条样本继续走产品编辑定稿链路：PUT 编辑 → finalize → 导出 PDF 存 run 目录。

    编辑策略：补填第一个「对话未提及」字段（医生手填路径，diff 可见 null→文本）；
    八字段全非空时回退为第一个字段的原文重放（仍验证 PUT → 定稿 → 导出链路）。
    要求 product 已到 draft_ready（首样本流程顺序由 run_batch 保证）。
    """
    consultation_id = product["consultation_id"]
    draft = product["draft"] or {key: None for key in DRAFT_FIELD_KEYS}
    null_keys = [key for key in DRAFT_FIELD_KEYS if draft.get(key) is None]
    if null_keys:
        field_key, text = null_keys[0], MANUAL_FILL_TEXT
    else:
        field_key = DRAFT_FIELD_KEYS[0]
        text = draft[field_key]["text"]

    edit = client.put(
        f"/api/consultations/{consultation_id}/draft-fields/{field_key}",
        json={"text": text},
    )
    if edit.status_code != 200:
        raise RuntimeError(f"首样本编辑字段 {field_key} 失败：HTTP {edit.status_code} {edit.text[:200]}")
    finalize = client.post(f"/api/consultations/{consultation_id}/finalize")
    if finalize.status_code != 200:
        raise RuntimeError(f"首样本定稿失败：HTTP {finalize.status_code} {finalize.text[:200]}")
    diff = client.get(f"/api/consultations/{consultation_id}/diff").json()["changes"]
    pdf = client.get(f"/api/consultations/{consultation_id}/export.pdf")
    if pdf.status_code != 200:
        raise RuntimeError(f"首样本导出 PDF 失败：HTTP {pdf.status_code} {pdf.text[:200]}")

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = run_dir / f"{product['sample_id']}.pdf"
    pdf_path.write_bytes(pdf.content)
    return {
        "edited_field_key": field_key,
        "edited_field_label": FIELD_LABELS[field_key],
        "edited_text": text,
        "finalized": True,
        "diff": diff,
        "pdf_file": pdf_path.name,
        "pdf_size_bytes": len(pdf.content),
    }


def _check_cell(ok: bool | None) -> str:
    return "通过" if ok else "—"


def render_report(manifest: dict, products: list[dict]) -> str:
    """渲染报告骨架 markdown（中文）。

    契约校验汇总表与编造核对清单表由本批产物直接生成；think/format 结论、
    35B/8B 对照为占位节（真机评测后人工/T4 填写）；编造核对清单带
    「医生判定（待复核）」列——锚点即依据定位，不做自动语义判定。
    """
    lines: list[str] = []
    impl_desc = manifest["impl"]
    if manifest.get("model"):
        impl_desc += f"（模型 {manifest['model']}，Ollama 地址 {manifest.get('base_url') or '-'}）"
    else:
        impl_desc += "（无模型，确定性假件）"
    lines += [
        f"# 评测报告（骨架）— {manifest['run_id']}",
        "",
        f"- 运行时间：{manifest['created_at']}",
        f"- 抽取实现：{impl_desc}",
        f"- 样本：{manifest['sample_count']} 条（剧本目录 {manifest.get('scripts_dir') or '-'}，"
        f"gold 目录 {manifest.get('gold_dir') or '-'}）",
        "- 逐样本产物：本目录 `<sample_id>.json`（格式说明见 evals/run.py 模块 docstring，"
        "是 T4 离线重算评分的输入）",
    ]
    pdf_samples = [
        p for p in products if p.get("first_sample_walk") and p["first_sample_walk"].get("pdf_file")
    ]
    if pdf_samples:
        walk = pdf_samples[0]["first_sample_walk"]
        lines.append(
            f"- 首样本定稿导出：`{walk['pdf_file']}`"
            f"（编辑字段 {walk.get('edited_field_label') or walk['edited_field_key']} → 定稿 → 导出）"
        )
    lines.append("")

    # 一、契约校验汇总
    lines += [
        "## 一、契约校验汇总",
        "",
        "| 样本 | 状态 | schema | 锚点 | null 语义 | 非空字段 | 结论 |",
        "|---|---|---|---|---|---|---|",
    ]
    for product in products:
        contract = product["contract"]
        stats = product["anchor_stats"] or {}
        if contract is None:
            verdict = f"失败：{md_cell(product['error'])}"
            nonempty = "—"
            schema_ok = anchor_ok = null_ok = None
        else:
            schema_ok = contract["schema"]["ok"]
            anchor_ok = contract["anchors"]["ok"]
            null_ok = contract["null_semantics"]["ok"]
            verdict = "通过" if contract["valid"] else "不通过"
            nonempty = f"{stats.get('nonempty_field_count', '—')}/8"
        lines.append(
            f"| {product['sample_id']} | {product['status']} "
            f"| {_check_cell(schema_ok)} | {_check_cell(anchor_ok)} | {_check_cell(null_ok)} "
            f"| {nonempty} | {verdict} |"
        )
    lines += [
        "",
        "判读口径：schema=初稿符合 contracts/draft.schema.json；锚点=锚点均指向真实转写"
        "分段；null 语义=8 键恒在、对话未提及的字段为 null（ADR-0004 禁止编造）。",
        "",
    ]

    # 二、编造核对清单（供人工判读）
    lines += [
        "## 二、编造核对清单（供人工判读）",
        "",
        "非空字段文本与其锚点分段原文并排。锚点即依据定位，本表不做自动语义判定；"
        "请医生在「医生判定」列逐行填写：**有依据 / 无依据**。",
        "",
        "| 样本 | 字段 | 字段文本 | 依据（锚点分段原文） | 医生判定（待复核） |",
        "|---|---|---|---|---|",
    ]
    for product in products:
        for row in product["fabrication_check"]:
            anchors = "<br>".join(
                f"[{seg['segment_id']}] {seg['speaker']}：{md_cell(seg['text'])}"
                for seg in row["anchor_segments"]
            )
            lines.append(
                f"| {product['sample_id']} | {row['field_label']} | {md_cell(row['text'])} "
                f"| {anchors} | （待复核） |"
            )
    lines.append("")

    # 三、think/format 结论（占位）
    lines += [
        "## 三、think/format 结论（占位）",
        "",
        "- think 模式结论：（待填：真机评测后按 backend/app/ollama_extractor.py 冒烟记录补结论）",
        "- format（结构化输出）结论：（待填：契约 schema 作为 format 的可行性与稳定性）",
        "",
    ]

    # 四、35B / 8B 对照（占位）
    lines += [
        "## 四、35B / 8B 对照（占位）",
        "",
        "T5 用 `--model` 分别以 35B 档 / 8B 档各跑一批后填写；"
        "数据来源为两个 run 目录的逐样本 JSON（run.json 的 impl/model 字段分组）。",
        "",
        "| 指标 | 35B 档 | 8B 档 |",
        "|---|---|---|",
        "| 契约通过率 | 待填 | 待填 |",
        "| 抽取调用耗时均值（ms） | 待填 | 待填 |",
        "| 锚点剔除数（编造锚点） | 待填 | 待填 |",
        "| 编造核对清单无依据行数 | 待填 | 待填 |",
        "",
    ]

    # 五、耗时统计（本批）
    lines += [
        "## 五、耗时统计（本批）",
        "",
        "| 样本 | 上传→初稿就绪 (ms) | 抽取调用 (ms) |",
        "|---|---|---|",
    ]
    for product in products:
        durations = product["durations_ms"]
        lines.append(
            f"| {product['sample_id']} "
            f"| {md_cell(durations.get('upload_to_draft_ready'))} "
            f"| {md_cell(durations.get('extractor_call'))} |"
        )
    lines.append("")
    return "\n".join(lines)


#: 跑批默认根目录（gitignored）：data/scripts 剧本、data/gold 金标、data/runs 产物。
_DATA_DIR = Path(__file__).resolve().parent / "data"


def default_run_id(impl: str, model: str | None, now: datetime | None = None) -> str:
    """run 目录名：时间戳 + 实现标识；ollama 档追加净化后的模型名（T5 两批可区分）。"""
    timestamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    if impl == "ollama" and model:
        return f"{timestamp}-{sanitize_tag(model)}"
    return f"{timestamp}-{impl}"


def run_batch(
    *,
    scripts_dir: Path,
    gold_dir: Path | None,
    out_root: Path,
    extractor: Extractor,
    impl: str,
    model: str | None = None,
    base_url: str | None = None,
    run_id: str | None = None,
    limit: int | None = None,
    poll_interval_s: float = 0.2,
    poll_timeout_s: float = 600.0,
    fewshot: FewShotMonitor | None = None,
) -> dict:
    """对剧本目录全量跑批，产物落 <out_root>/<run_id>/，返回运行清单（即 run.json）。

    单样本失败不中断跑批（失败信息记入产物与清单）；首条样本成功后继续走
    编辑 → 定稿 → 导出 PDF 链路。fewshot 传入 --fewshot 臂的监控器
    （FewShotTransport，见 FewShotMonitor 协议）时 manifest 追加 fewshot 节
    （样例库与检索配置，可溯源），逐样本产物记录样例来源。
    """
    scripts = sorted(Path(scripts_dir).glob("*.json"))
    if not scripts:
        raise FileNotFoundError(
            f"剧本目录为空或不存在：{scripts_dir}。请先在 backend/ 下运行 "
            "`.venv/bin/python -m evals.sample` 生成剧本，再用 --scripts-dir 指定目录"
        )
    if limit is not None:
        scripts = scripts[:limit]

    meta = RunMeta(
        run_id=run_id or default_run_id(impl, model),
        impl=impl,
        model=model,
        base_url=base_url,
    )
    run_dir = Path(out_root) / meta.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    timing = TimingExtractor(extractor)
    # 本次跑批独享一套数据库/音频目录（落 run 目录内，gitignored，供失败排查）
    config = AppConfig(db_path=run_dir / "eval.db", audio_dir=run_dir / "audio")
    app = create_eval_app(config, Path(scripts_dir), timing)

    manifest: dict = {
        "run_id": meta.run_id,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "impl": meta.impl,
        "model": meta.model,
        "base_url": meta.base_url,
        "scripts_dir": str(scripts_dir),
        "gold_dir": str(gold_dir) if gold_dir else None,
        "sample_count": len(scripts),
        "samples": [],
    }
    if fewshot is not None:
        manifest["fewshot"] = fewshot.describe()  # 臂配置溯源：样例库/k/条数

    products: list[dict] = []
    with TestClient(app) as client:
        for index, script_path in enumerate(scripts):
            product = run_sample(
                client,
                script_path,
                run_meta=meta,
                gold_dir=gold_dir,
                timing=timing,
                poll_interval_s=poll_interval_s,
                poll_timeout_s=poll_timeout_s,
                fewshot=fewshot,
            )
            if index == 0 and product["status"] == "draft_ready":
                try:
                    product["first_sample_walk"] = walk_first_sample(client, product, run_dir)
                except Exception as exc:  # noqa: BLE001 —— 首样本链路失败不拖垮整批
                    product["first_sample_walk"] = {"error": f"首样本编辑定稿导出失败：{exc}"}
            dump_json(run_dir / f"{product['sample_id']}.json", product)
            products.append(product)
            manifest["samples"].append(
                {
                    "sample_id": product["sample_id"],
                    "status": product["status"],
                    "contract_valid": product["contract"]["valid"] if product["contract"] else None,
                    "result_file": f"{product['sample_id']}.json",
                    "pdf_file": (
                        product["first_sample_walk"].get("pdf_file")
                        if product["first_sample_walk"]
                        else None
                    ),
                }
            )

    dump_json(run_dir / "run.json", manifest)
    (run_dir / "report.md").write_text(render_report(manifest, products), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.run",
        description="评测跑批：剧本目录全量 → run 目录（逐样本 JSON + 报告骨架 + 首样本 PDF）",
    )
    parser.add_argument(
        "--impl", choices=["fake", "ollama"],
        default=os.environ.get("EVAL_IMPL", "fake"),
        help="抽取实现：fake 假件（默认，自测用）/ ollama 真实抽取",
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL),
        help=f"ollama 服务地址（默认 {DEFAULT_BASE_URL}）",
    )
    parser.add_argument(
        "--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        help=f"ollama 模型名（默认 {DEFAULT_MODEL}；T5 换模型名跑两批）",
    )
    parser.add_argument("--scripts-dir", type=Path, default=_DATA_DIR / "scripts",
                        help="剧本目录（默认 evals/data/scripts）")
    parser.add_argument("--gold-dir", type=Path, default=_DATA_DIR / "gold",
                        help="gold 目录（默认 evals/data/gold，缺文件时产物 gold 为 null）")
    parser.add_argument("--out", type=Path, default=_DATA_DIR / "runs",
                        help="run 目录根，产物落 <out>/<run_id>/（默认 evals/data/runs）")
    parser.add_argument("--limit", type=int, default=None, help="只跑前 N 条样本（冒烟）")
    parser.add_argument("--run-id", default=None, help="run 目录名（默认 时间戳-实现[-模型]）")
    parser.add_argument("--poll-timeout", type=float, default=600.0,
                        help="单样本等待终态的超时秒数（默认 600，35B 首次调用含模型加载）")
    parser.add_argument(
        "--fewshot", type=str, nargs="?", const="", metavar="样例库",
        help="启用 few-shot 臂（#28）：按样本检索 top-k 相似样例注入抽取 prompt；"
             "可选值=样例库 JSON 路径（缺省 evals/data/fewshot/fewshot-library.json），"
             "对照组=不加本参数的 baseline 形态；需 --impl ollama",
    )
    # 臂位模块延迟导入（约束=不进模块级，verify_gate 等库用法零成本；CLI 内提前到
    # 构参阶段，因 --fewshot-k 默认值须在 add_argument 求值时可得且与
    # evals.fewshot.DEFAULT_K 同源——不再写死第二份 3）
    from evals import fewshot as fewshot_mod

    parser.add_argument("--fewshot-k", type=int, default=fewshot_mod.DEFAULT_K,
                        help=f"few-shot 臂每样本注入的样例条数（默认 {fewshot_mod.DEFAULT_K}）")
    args = parser.parse_args(argv)

    if args.fewshot is not None and args.impl != "ollama":
        parser.error("--fewshot 需要 --impl ollama（真实抽取才注入样例）")
    fewshot_monitor = None
    extractor: Extractor
    if args.fewshot is not None:
        library_path = (
            Path(args.fewshot) if args.fewshot else fewshot_mod.DEFAULT_LIBRARY_PATH
        )
        try:
            library = fewshot_mod.load_example_library(library_path)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        extractor, fewshot_monitor = fewshot_mod.build_arm_extractor(
            model=args.model, base_url=args.base_url, library=library, k=args.fewshot_k
        )
    else:
        extractor = build_extractor(args.impl, base_url=args.base_url, model=args.model)

    try:
        manifest = run_batch(
            scripts_dir=args.scripts_dir,
            gold_dir=args.gold_dir if args.gold_dir.is_dir() else None,
            out_root=args.out,
            extractor=extractor,
            impl=args.impl,
            model=args.model if args.impl == "ollama" else None,
            base_url=args.base_url if args.impl == "ollama" else None,
            run_id=args.run_id,
            limit=args.limit,
            poll_timeout_s=args.poll_timeout,
            fewshot=fewshot_monitor,
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))  # 打印用法与中文提示，退出码 2

    run_dir = args.out / manifest["run_id"]
    passed = sum(1 for s in manifest["samples"] if s["contract_valid"])
    print(f"跑批完成：{manifest['sample_count']} 条样本 → {run_dir}")
    print(f"契约校验通过 {passed}/{manifest['sample_count']}；报告 {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
