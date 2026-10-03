"""结构化 pass 引擎（evals._judge_client，票 #39 / spec #31）测试：一个引擎两个 adapter。

判定器（evals.score_semantic.SemanticJudge）与核验器（evals.verify_gate.FieldVerifier）
的内部骨架——format schema 构建、双 prompt、逐项 validator、重试语义（含矛盾处置链）、
幂等缓存主循环、崩溃谷填充、think 关键字——收敛为引擎一份后，本文件锚定：

- 冻结母版（重构前 f00b9ef 实算锚定）：两 adapter 经公共调用缝发出的 system/user
  prompt 逐字节哈希不变（含矛盾修正指令变体）——重构是纯收敛，prompt 零漂移
- 一个引擎两个 adapter：两类是 StructuredPassClient 子类、共享同一 call/retry
  函数对象；think 关键字（及其 ADR-0006 对照注释）只在引擎构造一处
- 引擎骨架（合成 adapter）：kwargs 形态 / 空条目零调用 / 错误消息口吻经配置注入 /
  system prompt 共享尾与 user prompt 共享骨架（转写编号 + 分节 + 逐条渲染 + 崩溃谷填充）
- 重试语义集中引擎一处：纯重试（无矛盾策略）与矛盾处置链（附修正指令重判 →
  可归并按安全方向归并 / 不可归并抛出）都在引擎，adapter 只声明策略配置
- 幂等缓存一套序列化格式：多版本分区格式为唯一格式，旧单版本格式（判定层
  judge-v1 及以前 / 核验层 verify-v1/v2 的 verifier-gate-cache.json）读入即迁移、
  写回统一格式；既有核验门缓存重跑零模型调用（迁移证据）
- run_pass 主循环：命中缓存零调用 / 空条目跳过 / 样本级降级钩子 vs 中止钩子

既有行为（评分/核验产物语义与数值）由 test_eval_score_semantic / test_eval_verify_gate
/ test_eval_judge_client 原样锚定，此处只测引擎层新增契约。
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import pytest

from evals._judge_client import (
    PAD_LINE,
    PROMPT_CHAR_FLOOR,
    ContradictionPolicy,
    StructuredPassClient,
    VersionedResponseCache,
    envelope_schema,
    field_key_property,
    load_cache_versions,
    run_pass,
)
from evals.score_semantic import SemanticJudge, _contradiction_correction
from evals.verify_gate import FieldVerifier, gate_run

from eval_run_fixture import (
    OLLAMA_RUN_META,
    build_run_dir as _build_run_dir,
    dump,
    make_product as _make_product,
    value,
)

BACKEND_EVALS = Path(__file__).resolve().parent.parent / "evals"


# ---------- 夹具：mock 传输与固定输入（与冻结母版锚定输入一致） ----------

SEGMENTS = [
    {"id": 1, "speaker": "医生", "start_ms": 0, "end_ms": 10, "text": "孩子怎么不舒服？"},
    {"id": 2, "speaker": "患者", "start_ms": 10, "end_ms": 30, "text": "又吐又泻了三天，晚上厉害，还有点发烧。"},
]
JUDGE_ITEMS = [
    {"field_key": "chief_complaint", "gold_text": "腹泻伴呕吐", "model_text": "又吐又泻"},
    {"field_key": "physical_examination", "gold_text": None, "model_text": "体温37.8℃"},
]
VERIFY_ITEMS = [
    {"field_key": "chief_complaint", "model_text": "又吐又泻3天", "anchor_segment_ids": [1, 2]},
    {"field_key": "diagnosis", "model_text": "小儿肺炎", "anchor_segment_ids": [1]},
]


class FakeResponse:
    def __init__(self, content: str | None):
        self.message = type("Message", (), {"content": content})()


class RecordingTransport:
    """mock 传输：记录请求参数（含键序），按队列依次返回预设响应。"""

    def __init__(self, contents):
        self.contents = list(contents)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.contents:
            raise AssertionError("mock 传输被意外多次调用")
        return FakeResponse(self.contents.pop(0))


def _judge_ok_response() -> str:
    return json.dumps({"fields": [
        {"field_key": "chief_complaint", "verdict": "命中", "rationale": "同义改写",
         "gold_entities": [], "model_entities": [], "matched_pairs": [],
         "transcript_grounded": True, "fabrication_severity": "none"},
        {"field_key": "physical_examination", "verdict": "错", "rationale": "无依据",
         "gold_entities": [], "model_entities": [], "matched_pairs": [],
         "transcript_grounded": False, "fabrication_severity": "minor"},
    ]}, ensure_ascii=False)


def _verify_ok_response() -> str:
    return json.dumps({"fields": [
        {"field_key": "chief_complaint", "anchor_supported": True, "correct_field": True,
         "rationale": "有依据"},
        {"field_key": "diagnosis", "anchor_supported": False, "correct_field": True,
         "rationale": "无依据"},
    ]}, ensure_ascii=False)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------- 切片 0：冻结母版（重构前 f00b9ef 实算；纯收敛的逐字节锚定） ----------

#: 以下五个哈希由重构前（integration/spec-31 @ f00b9ef）的 SemanticJudge /
#: FieldVerifier 对上述固定输入实算而来——判定/核验 prompt 逐字节不变的证据。
JUDGE_SYSTEM_PIN = "0b77f262cbe9a0785ef585fa8fea9e88f400c7f5ed00ee02816e5f394eca21bd"
JUDGE_USER_PIN = "8bdc0c78cc1d4ed9dc663cd122514bb861c315f9cf326f31338eb690af72aae2"
JUDGE_USER_CORRECTED_PIN = "c44ef35b1f0969327a5ec16caa3801ca08909bbed3819d7cf09d98263c1ee754"
VERIFY_SYSTEM_PIN = "1796b6dd4da820bc2c0ad9cc52b5ce132db19ac39a5530a607f1548e0713bddb"
VERIFY_USER_PIN = "cf826c3df4979dce7e7dbea9ef4b2ed87c8464f7508008ef707e600caf226a3b"


def test_judge_prompts_byte_identical_to_pre_refactor():
    transport = RecordingTransport([_judge_ok_response()])
    judge = SemanticJudge(model="m", base_url="http://x", transport=transport)
    judge.judge_sample(JUDGE_ITEMS, SEGMENTS)
    call = transport.calls[0]
    assert _sha(call["messages"][0]["content"]) == JUDGE_SYSTEM_PIN
    assert _sha(call["messages"][1]["content"]) == JUDGE_USER_PIN
    # kwargs 键序与形态冻结（与重构前构造一致）
    assert list(call) == ["model", "messages", "format", "options", "think"]
    assert call["think"] is False and call["options"] == {"temperature": 0}

    correction = _contradiction_correction([
        "字段 chief_complaint 标注 transcript_grounded=true 却给出编造严重度 'minor'"
        "（全部内容有依据才为 true，存在无依据内容应为 false）",
    ])
    transport2 = RecordingTransport([_judge_ok_response()])
    SemanticJudge(model="m", base_url="http://x", transport=transport2).judge_sample(
        JUDGE_ITEMS, SEGMENTS, correction=correction
    )
    assert _sha(transport2.calls[0]["messages"][1]["content"]) == JUDGE_USER_CORRECTED_PIN


def test_verifier_prompts_byte_identical_to_pre_refactor():
    transport = RecordingTransport([_verify_ok_response()])
    verifier = FieldVerifier(model="m", base_url="http://x", transport=transport)
    verifier.verify_sample(VERIFY_ITEMS, SEGMENTS)
    call = transport.calls[0]
    assert _sha(call["messages"][0]["content"]) == VERIFY_SYSTEM_PIN
    assert _sha(call["messages"][1]["content"]) == VERIFY_USER_PIN
    assert list(call) == ["model", "messages", "format", "options", "think"]
    assert call["think"] is False and call["options"] == {"temperature": 0}


# ---------- 切片 1：一个引擎两个 adapter（骨架单源的结构性证据） ----------


def test_adapters_are_thin_subclasses_sharing_engine_skeleton():
    assert issubclass(SemanticJudge, StructuredPassClient)
    assert issubclass(FieldVerifier, StructuredPassClient)
    # 同一引擎函数对象（非各抄一份）
    assert SemanticJudge.call_sample is FieldVerifier.call_sample
    assert SemanticJudge.retry_sample is FieldVerifier.retry_sample
    assert SemanticJudge._parse_response.__func__ is FieldVerifier._parse_response.__func__
    # 两 adapter 的主流程都过引擎的 run_pass 幂等缓存主循环
    for name in ("score_semantic", "verify_gate"):
        source = (BACKEND_EVALS / f"{name}.py").read_text(encoding="utf-8")
        assert "run_pass(" in source, name


def test_think_kwarg_and_adr0006_comment_single_sourced_in_engine():
    """think 关键字与 ADR-0006 对照注释单处维护：请求构造点只在引擎模块。

    扫描传输调用 kwargs 的 dict 形态（同时含 messages 与 think 键——各层 rules
    文档里的 think 常量是产物溯源说明，不是请求构造，不计入）。
    """
    counts = {}
    for name in ("_judge_client.py", "score_semantic.py", "verify_gate.py"):
        tree = ast.parse((BACKEND_EVALS / name).read_text(encoding="utf-8"))
        n = 0
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = {
                key.value for key in node.keys
                if isinstance(key, ast.Constant)
            }
            if "messages" in keys and "think" in keys:
                n += 1
        counts[name] = n
    assert counts == {"_judge_client.py": 1, "score_semantic.py": 0, "verify_gate.py": 0}
    engine_source = (BACKEND_EVALS / "_judge_client.py").read_text(encoding="utf-8")
    assert "ADR-0006" in engine_source  # 对照注释随唯一构造点落在引擎


# ---------- 切片 2：引擎骨架（合成 adapter 声明差异面） ----------


class _SynthError(ValueError):
    """合成 pass 的响应错误类型（错误消息口吻经 LAYER 配置注入）。"""


class _SynthContradictionError(_SynthError):
    """合成矛盾异常：携 (说明, 可归并) 列表与已解析条目（同判定层矛盾形态）。"""

    def __init__(self, errors, result):
        super().__init__("；".join(message for message, _ in errors))
        self.errors = errors
        self.result = result


def _synth_validate_item(item, field_key):
    if not isinstance(item, dict) or not isinstance(item.get("ok"), bool):
        raise _SynthError(f"字段 {field_key} 的合成条目形态不合法：{item!r}")
    return item


def _synth_find_errors(result):
    errors = []
    for key, item in result.items():
        if item.get("suspicious"):
            errors.append((f"字段 {key} 标注 ok=true 却无依据", True))
        elif item.get("forbidden"):
            errors.append((f"字段 {key} 的矛盾无安全归并方向", False))
    return errors


def _synth_merge(result):
    for item in result.values():
        if item.get("suspicious"):
            item["ok"] = False
    return result


def _synth_format_schema():
    return envelope_schema({
        "type": "object",
        "properties": {
            "field_key": field_key_property(),
            "ok": {"type": "boolean"},
        },
        "required": ["field_key", "ok"],
        "additionalProperties": False,
    })


def _synth_system_prompt():
    from evals._judge_client import build_system_prompt

    return build_system_prompt("你是合成测试 pass。\n", _synth_format_schema())


class SyntheticClient(StructuredPassClient):
    """最小 adapter：只声明差异面，全部骨架来自引擎。"""

    LAYER = "合成层"
    ENTRY_LABEL = "合成条目"
    RESPONSE_ERROR = _SynthError
    VALIDATE_ITEM = staticmethod(_synth_validate_item)
    PROMPT_VERSION = "synth-v1"
    TIMEOUT_S = 0.5
    SECTION_HEADER = "【待合成字段】"
    RENDER_ITEM = staticmethod(lambda item: f"{item['field_key']}\n   值：{item['model_text']}")
    SYSTEM_PROMPT = staticmethod(_synth_system_prompt)
    FORMAT_SCHEMA = staticmethod(_synth_format_schema)


class ContradictorySyntheticClient(SyntheticClient):
    CONTRADICTION = ContradictionPolicy(
        error=_SynthContradictionError,
        find_errors=_synth_find_errors,
        correction=lambda messages: "【合成修正】" + "；".join(messages),
        merge=_synth_merge,
        log_subject="ok/依据",
        safe_direction="ok=false，保留其余",
    )


def _synth_response(*items) -> str:
    return json.dumps({"fields": [dict(item) for item in items]}, ensure_ascii=False)


def _synth_items():
    return [{"field_key": "chief_complaint", "model_text": "又吐又泻"}]


def test_engine_skeleton_builds_structured_call_with_shared_prompt_bones(tmp_path):
    transport = RecordingTransport([
        _synth_response({"field_key": "chief_complaint", "ok": True})
    ])
    client = SyntheticClient(model="synth-model", base_url="http://x", transport=transport)
    result = client.call_sample(_synth_items(), SEGMENTS)

    assert result == {"chief_complaint": {"field_key": "chief_complaint", "ok": True}}
    assert client.call_count == 1
    call = transport.calls[0]
    assert call["model"] == "synth-model"
    assert call["think"] is False and call["options"] == {"temperature": 0}
    assert call["format"] == _synth_format_schema()

    # system prompt：rubric（adapter 配置）+ 共享尾（schema 约束声明 + schema 本体）
    system = call["messages"][0]["content"]
    assert call["messages"][0]["role"] == "system"
    assert system.startswith("你是合成测试 pass。\n")
    assert system.endswith(
        "每个传入字段恰好输出一条判定（fields 数组），输出严格遵守以下 JSON Schema：\n"
        + json.dumps(_synth_format_schema(), ensure_ascii=False, indent=2)
    )

    # user prompt：共享骨架（带编号转写 + 分节头 + 逐条渲染 + 崩溃谷填充）
    user = call["messages"][1]["content"]
    assert call["messages"][1]["role"] == "user"
    assert user.startswith("【问诊转写】\n[1] 医生: 孩子怎么不舒服？")
    assert "【待合成字段】" in user
    assert "1. chief_complaint\n   值：又吐又泻" in user
    assert len(system) + len(user) >= PROMPT_CHAR_FLOOR
    assert set(user[user.index("\n请严格依据"):]) <= set("\n" + PAD_LINE)

    # 空条目：零调用直接返回空映射
    idle = RecordingTransport([])
    assert SyntheticClient(model="m", base_url="http://x", transport=idle).call_sample(
        [], SEGMENTS
    ) == {}
    assert idle.calls == []


def test_engine_parse_response_wording_comes_from_layer_config():
    keys = ["chief_complaint"]
    with pytest.raises(_SynthError, match="合成层未返回文本内容"):
        SyntheticClient._parse_response(FakeResponse(None), keys)
    with pytest.raises(_SynthError, match="合成层输出不是合法 JSON"):
        SyntheticClient._parse_response(FakeResponse("不是 JSON"), keys)
    with pytest.raises(_SynthError, match="字段 chief_complaint 的合成条目重复"):
        SyntheticClient._parse_response(
            FakeResponse(_synth_response(
                {"field_key": "chief_complaint", "ok": True},
                {"field_key": "chief_complaint", "ok": False},
            )),
            keys,
        )
    with pytest.raises(_SynthError, match="合成层缺条目"):
        SyntheticClient._parse_response(FakeResponse(_synth_response()), keys)


# ---------- 切片 3：重试语义（含矛盾处置链）集中引擎一处 ----------


def test_engine_plain_retry_without_contradiction_policy():
    transport = RecordingTransport(["不是 JSON", _synth_response(
        {"field_key": "chief_complaint", "ok": True})])
    client = SyntheticClient(model="m", base_url="http://x", transport=transport)

    result, merged = client.retry_sample(_synth_items(), SEGMENTS)

    assert merged is False and result["chief_complaint"]["ok"] is True
    assert len(transport.calls) == 2  # 首次 + 失败重试一次
    # 全部失败抛最后异常
    bad = RecordingTransport(["不是 JSON", "也不是 JSON"])
    with pytest.raises(_SynthError, match="不是合法 JSON"):
        SyntheticClient(model="m", base_url="http://x", transport=bad).retry_sample(
            _synth_items(), SEGMENTS
        )


def test_engine_contradiction_chain_corrected_retry_then_recovers():
    contradictory = _synth_response({"field_key": "chief_complaint", "ok": True,
                                     "suspicious": True})
    clean = _synth_response({"field_key": "chief_complaint", "ok": True})
    transport = RecordingTransport([contradictory, clean])
    client = ContradictorySyntheticClient(model="m", base_url="http://x", transport=transport)

    result, merged = client.retry_sample(_synth_items(), SEGMENTS)

    assert merged is False and result["chief_complaint"]["ok"] is True
    assert len(transport.calls) == 2
    first_user = transport.calls[0]["messages"][1]["content"]
    second_user = transport.calls[1]["messages"][1]["content"]
    assert "【合成修正】" not in first_user
    assert "【合成修正】字段 chief_complaint 标注 ok=true 却无依据" in second_user


def test_engine_persistent_mergeable_contradiction_merges_to_safe_direction():
    contradictory = _synth_response({"field_key": "chief_complaint", "ok": True,
                                     "suspicious": True})
    transport = RecordingTransport([contradictory, contradictory])
    client = ContradictorySyntheticClient(model="m", base_url="http://x", transport=transport)

    result, merged = client.retry_sample(_synth_items(), SEGMENTS)

    assert merged is True
    assert result["chief_complaint"]["ok"] is False  # 安全方向归并
    assert len(transport.calls) == 2  # 重判一次后归并，不再调用


def test_engine_unmergeable_contradiction_raises_after_retry():
    unmergeable = _synth_response({"field_key": "chief_complaint", "ok": True,
                                   "forbidden": True})
    transport = RecordingTransport([unmergeable, unmergeable])
    client = ContradictorySyntheticClient(model="m", base_url="http://x", transport=transport)

    with pytest.raises(_SynthContradictionError, match="无安全归并方向"):
        client.retry_sample(_synth_items(), SEGMENTS)
    assert len(transport.calls) == 2


def test_judge_contradiction_policy_is_engine_driven_configuration():
    """判定层的矛盾处置链经引擎执行：策略只是 SemanticClient 的声明面。"""
    assert isinstance(SemanticJudge.CONTRADICTION, ContradictionPolicy)
    assert SemanticJudge.CONTRADICTION.error.__name__ == "JudgeContradictionError"
    assert FieldVerifier.CONTRADICTION is None  # 核验层无矛盾概念 → 纯重试


# ---------- 切片 4：幂等缓存一套序列化格式（多版本分区为唯一格式） ----------


def test_versioned_cache_roundtrip_preserves_other_partitions(tmp_path):
    path = tmp_path / "synth-v1-cache.json"
    dump(path, {"old-v": {"s0": {"key": "k0", "response": {}}}})

    cache = VersionedResponseCache(path, "synth-v1")
    assert cache.lookup("s0", "k0") is None  # 其他版本分区不复用
    cache.record("s1", {"key": "k1", "response": {"ok": True}, "merged": False})
    assert cache.lookup("s1", "k1") == {"key": "k1", "response": {"ok": True}, "merged": False}
    cache.flush()

    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data) == ["old-v", "synth-v1"]  # 旧分区在前原样保留，新分区殿后
    assert data["old-v"]["s0"]["key"] == "k0"

    # 无新条目时不写（文件字节不动）；全新路径无新条目不建文件
    after_first_flush = path.read_bytes()
    VersionedResponseCache(path, "synth-v1").flush()
    assert path.read_bytes() == after_first_flush
    fresh = tmp_path / "fresh-cache.json"
    VersionedResponseCache(fresh, "synth-v1").flush()
    assert not fresh.exists()

    # force：核验门语义（即使零条目也落盘，门控产物目录恒带缓存文件）
    VersionedResponseCache(fresh, "synth-v1").flush(force=True)
    assert json.loads(fresh.read_text(encoding="utf-8")) == {"synth-v1": {}}


def test_versioned_cache_refresh_replaces_current_partition_only(tmp_path):
    path = tmp_path / "synth-v1-cache.json"
    dump(path, {
        "old-v": {"s0": {"key": "k0", "response": {}}},
        "synth-v1": {"s1": {"key": "stale", "response": {}}},
    })
    cache = VersionedResponseCache(path, "synth-v1", refresh=True)
    assert cache.lookup("s1", "stale") is None  # refresh：当前版本分区不复用
    cache.record("s1", {"key": "fresh", "response": {}, "merged": False})
    cache.flush()

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["old-v"]["s0"]["key"] == "k0"          # 其他版本分区保留
    assert data["synth-v1"] == {"s1": {"key": "fresh", "response": {}, "merged": False}}


def test_legacy_single_version_cache_migrates_in_memory(tmp_path):
    """旧单版本格式（judge-v1 及以前 / 核验层 verifier-gate-cache.json）读入即迁移。"""
    path = tmp_path / "cache.json"
    dump(path, {
        "prompt_version": "synth-v1",
        "entries": {"s1": {"key": "k1", "response": {"ok": True}}},
    })
    assert load_cache_versions(path) == {
        "synth-v1": {"s1": {"key": "k1", "response": {"ok": True}}}
    }
    cache = VersionedResponseCache(path, "synth-v1")
    hit = cache.lookup("s1", "k1")
    assert hit is not None and hit["response"] == {"ok": True}  # 命中：零模型调用
    assert cache.lookup("s1", "wrong") is None  # 键不匹配不复用

    # 版本不匹配的旧单版本文件：迁移为该版本分区后按版本隔离（当前版本空分区）
    other = tmp_path / "other.json"
    dump(other, {"prompt_version": "verify-v1", "entries": {"s1": {"key": "k1", "response": {}}}})
    assert VersionedResponseCache(other, "verify-v2").lookup("s1", "k1") is None

    # 文件缺失 / 损坏 / 异形：空分区（下次重建）
    garbage = tmp_path / "garbage.json"
    garbage.write_text("not json", encoding="utf-8")
    assert load_cache_versions(garbage) == {}
    assert load_cache_versions(tmp_path / "missing.json") == {}
    dump(garbage, [1, 2])
    assert load_cache_versions(garbage) == {}


def _stub_client(transport) -> SyntheticClient:
    return SyntheticClient(model="m", base_url="http://x", transport=transport)


def _synth_key(client, sample_id, items, segments):
    from evals._judge_client import cache_key

    return cache_key(client.PROMPT_VERSION, client.model, sample_id, items, segments)


def test_run_pass_loop_hit_skip_degrade_and_abort(tmp_path):
    ok = _synth_response({"field_key": "treatment_plan", "ok": True})
    transport = RecordingTransport(["不是 JSON", "不是 JSON", ok])
    client = _stub_client(transport)

    path = tmp_path / "synth-v1-cache.json"
    s1_key = _synth_key(client, "s1", _synth_items(), SEGMENTS)
    dump(path, {"synth-v1": {"s1": {"key": s1_key, "response": {"预填": True}}}})
    cache = VersionedResponseCache(path, "synth-v1")

    samples = [
        ("s1", _synth_items(), SEGMENTS),  # 命中缓存：零调用
        ("s2", [], SEGMENTS),              # 空条目：跳过
        ("s3", [{"field_key": "diagnosis", "model_text": "d"}], SEGMENTS),  # 失败 → 降级
        ("s4", [{"field_key": "treatment_plan", "model_text": "t"}], SEGMENTS),  # 成功
    ]
    outcome = run_pass(
        client, samples, cache=cache,
        on_sample_failure=lambda sample_id, exc: f"synth-failed: {exc}",
    )
    cache.flush()

    assert set(outcome.judged) == {"s1", "s4"}
    assert outcome.judged["s1"] == {"预填": True}   # 缓存响应原样复用
    assert outcome.judged["s4"]["treatment_plan"]["ok"] is True
    assert set(outcome.degraded) == {"s3"}
    assert outcome.degraded["s3"].startswith("synth-failed: ")
    assert isinstance(outcome.last_failure, _SynthError)
    assert outcome.merged_flags == {"s1": False, "s4": False}
    assert len(transport.calls) == 3  # s3 两次（重试）+ s4 一次；s1/s2 零调用

    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data["synth-v1"]) == {"s1", "s4"}  # 降级样本不写缓存（可重试）
    assert data["synth-v1"]["s1"]["response"] == {"预填": True}  # 命中条目原样写回

    # 中止钩子：核验层语义（钩子里抛层错误 → 整批中止、不写缓存）
    def abort(sample_id, exc):
        raise RuntimeError("中止整批")

    aborting = RecordingTransport(["不是 JSON", "不是 JSON"])
    abort_client = _stub_client(aborting)
    with pytest.raises(RuntimeError, match="中止整批"):
        run_pass(
            abort_client,
            [("s9", [{"field_key": "diagnosis", "model_text": "d"}], SEGMENTS)],
            cache=None,
            on_sample_failure=abort,
        )
    assert len(aborting.calls) == 2

    # on_sample_failure=None：失败原样上抛
    with pytest.raises(_SynthError):
        run_pass(_stub_client(RecordingTransport(["不是 JSON", "不是 JSON"])),
                 [("s9", _synth_items(), SEGMENTS)])


# ---------- 切片 5：核验门既有缓存迁移（旧格式重跑零模型调用） ----------

GATE_RUN_META = {**OLLAMA_RUN_META, "run_id": "run-engtest"}

NULL_DRAFT = {key: None for key in (
    "chief_complaint", "present_illness", "past_history", "allergy_history",
    "physical_examination", "auxiliary_examination", "diagnosis", "treatment_plan",
)}


def _gate_products():
    return [
        _make_product(
            "e1",
            draft={**NULL_DRAFT, "chief_complaint": value("又吐又泻3天", [1, 2])},
            gold_report={"主诉": "又吐又泻3天", "现病史": None, "既往史": None,
                         "辅助检查": None, "诊断": None, "建议": None},
            run_meta=GATE_RUN_META,
        ),
    ]


def _gate_response() -> str:
    return json.dumps({"fields": [{
        "field_key": "chief_complaint", "anchor_supported": True,
        "correct_field": True, "rationale": "转写两分段支撑主诉内容",
    }]}, ensure_ascii=False)


def test_gate_rerun_migrates_legacy_verifier_cache_zero_calls(tmp_path):
    """既有门控目录的 verifier-gate-cache.json 为旧单版本格式：重跑零模型调用，
    写回统一多版本分区格式（票 #39 缓存迁移决策的可见证据）。"""
    source = _build_run_dir(tmp_path, _gate_products(), run_meta=GATE_RUN_META,
                            run_id="run-engtest", fill_derived=True)
    out = tmp_path / "run-engtest-gated"
    first = FieldVerifier(model="m", base_url="http://x",
                          transport=RecordingTransport([_gate_response()]))
    gate_run(source, out_dir=out, verifier=first)

    cache = out / "verifier-gate-cache.json"
    unified = json.loads(cache.read_text(encoding="utf-8"))
    entry = unified["verify-v2"]["e1"]
    # 人为退回旧单版本格式（核验层重构前的落盘形态；条目无 merged 键）
    dump(cache, {"prompt_version": "verify-v2",
                 "entries": {"e1": {"key": entry["key"], "response": entry["response"]}}})

    second = FieldVerifier(model="m", base_url="http://x", transport=RecordingTransport([]))
    gate_run(source, out_dir=out, verifier=second)

    assert second.transport.calls == []  # 旧格式迁移命中：零模型调用
    assert second.call_count == 0
    migrated = json.loads(cache.read_text(encoding="utf-8"))
    assert set(migrated) == {"verify-v2"}  # 写回统一格式（顶层键 = 版本分区）
    assert migrated["verify-v2"]["e1"]["key"] == entry["key"]
    assert migrated["verify-v2"]["e1"]["response"] == entry["response"]
