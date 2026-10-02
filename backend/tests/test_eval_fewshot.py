"""动态 few-shot 载具测试(#28):mock 传输层与合成数据,不打真服务器、零数据集原文。

被测缝:evals/fewshot.py —— 样例库构建器(金标六字段映射 8 字段 schema + 归一化
重叠启发式锚点,产物过契约出口校验)、字符二元组 TF-IDF 余弦检索器(排序确定、
同病种优先)、few-shot 臂位包装传输层(仅注入样例消息这一个维度,先例
think_ab.ArmTransport),以及 evals.run 的 --fewshot 接线(逐样本产物记录样例来源)。

测试数据全部为本文件内合成的迷你 IMCS-21 形态记录(字段名/结构与 train.json
一致,内容为自编对话),不复制任何数据集原文(ADR-0009)。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.contracts import draft_validation_errors
from app.extraction import DRAFT_FIELD_KEYS, TranscriptSegmentWithId
from app.fake_extractor import FakeExtractor
from evals.eval_app import create_eval_app
from evals.run import RunMeta, TimingExtractor, run_batch, run_sample


# ---------- 合成迷你 train 记录(结构同 IMCS-21,内容自编) ----------


def make_record(disease: str, dialogue: list[tuple[str, str]], report: dict) -> dict:
    return {
        "diagnosis": disease,
        "self_report": "",
        "explicit_info": {},
        "implicit_info": {},
        "dialogue": [
            {
                "sentence_id": index,
                "speaker": speaker,
                "sentence": text,
                "dialogue_act": "",
                "BIO_label": "",
                "symptom_norm": "",
                "symptom_type": "",
            }
            for index, (speaker, text) in enumerate(dialogue, start=1)
        ],
        "report": [dict(report)],
    }


COUGH_A = make_record(
    "小儿咳嗽",
    [
        ("医生", "孩子哪里不舒服？"),
        ("患者", "咳嗽四天了，晚上咳得厉害。"),
        ("医生", "听着像上呼吸道感染，有痰吗？发烧吗？"),
        ("患者", "有白痰，不发烧。以前否认药物过敏，没有慢性病。"),
        ("医生", "先对症止咳，多饮水，观察两天。"),
    ],
    {
        "主诉": "咳嗽4天",
        "现病史": "咳嗽4天，夜间加重，咳白痰，无发热",
        "既往史": "否认药物过敏",
        "辅助检查": "未见异常",
        "诊断": "上呼吸道感染",
        "建议": "对症止咳，多饮水",
    },
)

COUGH_B = make_record(
    "小儿咳嗽",
    [
        ("医生", "孩子怎么了？"),
        ("患者", "咳嗽一个礼拜，有黄痰。"),
        ("患者", "以前吃青霉素起过皮疹，其他没有。"),
        ("医生", "那先止咳化痰处理。"),
    ],
    {
        "主诉": "咳嗽7天",
        "现病史": "咳嗽7天，咳黄痰",
        "既往史": "对青霉素过敏",
        "辅助检查": "暂无",
        "诊断": "急性咳嗽",
        "建议": "止咳化痰",
    },
)

COUGH_C = make_record(
    "小儿咳嗽",
    [
        ("医生", "宝宝怎么咳嗽了？"),
        ("患者", "咳嗽两天，干咳没痰。"),
        ("医生", "精神还好吧？回去多喝水。"),
    ],
    {
        "主诉": "干咳2天",
        "现病史": "干咳2天，无痰",
        "既往史": "无特殊",
        "辅助检查": "未做",
        "诊断": "小儿咳嗽",
        "建议": "观察，多饮水",
    },
)

DIARRHEA = make_record(
    "小儿腹泻",
    [
        ("医生", "宝宝拉肚子，腹泻几天了？"),
        ("患者", "腹泻两天了，水样便，一天七八次。"),
        ("医生", "呕吐吗？精神怎么样？"),
        ("患者", "不吐，精神还行，尿量少了一点。"),
        ("医生", "口服补液盐，注意饮食卫生。"),
    ],
    {
        "主诉": "腹泻2天",
        "现病史": "腹泻2天，水样便，无呕吐",
        "既往史": "无特殊",
        "辅助检查": "便常规未见异常",
        "诊断": "小儿腹泻",
        "建议": "口服补液，注意饮食",
    },
)

DYSPEPSIA = make_record(
    "小儿消化不良",
    [
        ("医生", "孩子最近吃饭怎么样？"),
        ("患者", "肚子胀，不想吃饭，大便酸臭。"),
        ("医生", "腹胀多久了？"),
        ("患者", "三四天了。"),
        ("医生", "考虑消化不良，少量多餐。"),
    ],
    {
        "主诉": "腹胀伴纳差3天",
        "现病史": "腹胀，食欲下降，大便酸臭",
        "既往史": "无",
        "辅助检查": "未查",
        "诊断": "小儿消化不良",
        "建议": "少量多餐",
    },
)


def mini_records() -> dict[str, dict]:
    """五条合成记录(source_id 乱序写入,构建器应按 source_id 排序定编号)。"""
    return {
        "9003": DIARRHEA,
        "9001": COUGH_A,
        "9005": COUGH_C,
        "9002": COUGH_B,
        "9004": DYSPEPSIA,
    }


def build_mini_library():
    from evals.fewshot import build_library_payload

    return build_library_payload(mini_records(), train_json=Path("train-test.json"))


# ---------- 切片 1:样例库构建器 ----------


def test_build_examples_map_gold_fields_with_real_anchors():
    from evals.fewshot import EXAMPLE_ID_PREFIX

    payload = build_mini_library()
    examples = payload["examples"]

    assert payload["example_count"] == 5
    # 按 source_id 升序编号(乱序写入不改变确定性编号)
    assert [ex["source_id"] for ex in examples] == ["9001", "9002", "9003", "9004", "9005"]
    assert [ex["example_id"] for ex in examples] == [
        f"{EXAMPLE_ID_PREFIX}-{i:04d}" for i in range(1, 6)
    ]

    first = examples[0]
    assert first["disease"] == "小儿咳嗽"
    # 六个 gold 字段逐字映射;查体恒 null(IMCS-21 gold 无此字段)
    assert set(first["draft"]) == set(DRAFT_FIELD_KEYS)
    assert first["draft"]["chief_complaint"] == {"text": "咳嗽4天", "anchor_segment_ids": [2]}
    assert first["draft"]["physical_examination"] is None
    # 既往史「否认药物过敏」→ 过敏史 null;金标空表述(暂无/未做/无)→ null
    assert first["draft"]["allergy_history"] is None
    assert examples[1]["draft"]["auxiliary_examination"] is None
    # 全部样例:锚点编号都真实存在于该样例分段范围(验收红线)
    for ex in examples:
        seg_count = len(ex["segments"])
        for key, value in ex["draft"].items():
            if value is None:
                continue
            assert value["anchor_segment_ids"], f"{ex['example_id']}.{key} 无锚点"
            for anchor in value["anchor_segment_ids"]:
                assert 1 <= anchor <= seg_count, (
                    f"{ex['example_id']}.{key} 锚点 {anchor} 越界(分段数 {seg_count})"
                )


def test_build_examples_pass_contract_exit_validation():
    payload = build_mini_library()

    for ex in payload["examples"]:
        assert draft_validation_errors(ex["draft"]) == [], (
            f"{ex['example_id']} 未过契约出口校验"
        )


def test_build_examples_allergy_affirmed_maps_allergen_text():
    payload = build_mini_library()
    second = payload["examples"][1]  # COUGH_B:既往史「对青霉素过敏」

    allergy = second["draft"]["allergy_history"]
    assert allergy is not None
    assert "青霉素" in allergy["text"]
    assert allergy["anchor_segment_ids"] == [3]  # 「以前吃青霉素起过皮疹」所在分段


def test_build_examples_zero_overlap_field_drops_to_null_with_stats():
    payload = build_mini_library()

    # COUGH_A 的辅助检查「未见异常」与对话零重叠:无从锚定,降 null 并计数
    first = payload["examples"][0]
    assert first["draft"]["auxiliary_examination"] is None
    stats = payload["stats"]
    assert stats["unanchored_field_counts"]["auxiliary_examination"] >= 1
    assert stats["nonempty_field_counts"]["chief_complaint"] == 5


def test_build_examples_rejects_record_without_report():
    from evals.fewshot import build_library_payload

    broken = {"9100": {"diagnosis": "小儿咳嗽", "dialogue": COUGH_A["dialogue"], "report": []}}
    with pytest.raises(ValueError, match="report"):
        build_library_payload(broken, train_json=Path("train-test.json"))


def test_build_library_deterministic_bytes():
    from evals.fewshot import build_library_payload

    payload_a = build_library_payload(mini_records(), train_json=Path("train.json"))
    payload_b = build_library_payload(mini_records(), train_json=Path("train.json"))
    assert json.dumps(payload_a, ensure_ascii=False, sort_keys=False) == json.dumps(
        payload_b, ensure_ascii=False, sort_keys=False
    )


def test_save_and_load_library_roundtrip(tmp_path):
    from evals.fewshot import load_example_library, save_library

    payload = build_mini_library()
    path = tmp_path / "fewshot-library.json"
    save_library(payload, path)

    library = load_example_library(path)
    assert library.example_count == 5
    by_id = {ex.example_id: ex for ex in library.examples}
    assert by_id["imcs21-train-0001"].draft["chief_complaint"]["text"] == "咳嗽4天"
    assert by_id["imcs21-train-0001"].disease == "小儿咳嗽"
    # 载荷键序按 DRAFT_FIELD_KEYS(样例 assistant 消息的 JSON 形态与契约一致)
    assert list(by_id["imcs21-train-0001"].draft) == list(DRAFT_FIELD_KEYS)
    assert library.meta["example_count"] == 5


def test_load_library_missing_file_raises_with_hint(tmp_path):
    from evals.fewshot import load_example_library

    with pytest.raises(FileNotFoundError, match="evals.fewshot build"):
        load_example_library(tmp_path / "nope.json")


# ---------- 切片 2:字符二元组 TF-IDF 检索器 ----------


def make_retriever():
    from evals.fewshot import BigramTfidfRetriever, load_example_library

    payload = build_mini_library()
    path = Path(__file__).parent / "_fewshot_tmp_library.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    try:
        return BigramTfidfRetriever(load_example_library(path).examples)
    finally:
        path.unlink()


def dialogue_text(record: dict) -> str:
    return "\n".join(utt["sentence"] for utt in record["dialogue"])


def test_retrieve_is_deterministic():
    retriever = make_retriever()

    first = retriever.retrieve(dialogue_text(COUGH_A), k=3)
    second = retriever.retrieve(dialogue_text(COUGH_A), k=3)

    assert first == second
    assert len(first) == 3
    assert all(isinstance(example_id, str) for example_id, _score in first)


def test_retrieve_prefers_self_and_same_disease():
    retriever = make_retriever()

    hits = retriever.retrieve(dialogue_text(COUGH_A), k=3)

    # 自身(9001=imcs21-train-0001)余弦=1 居首;top-3 全部同病种(原型已验证的性质)
    assert hits[0][0] == "imcs21-train-0001"
    library_disease = {"imcs21-train-0001": "小儿咳嗽", "imcs21-train-0002": "小儿咳嗽",
                       "imcs21-train-0003": "小儿腹泻", "imcs21-train-0004": "小儿消化不良",
                       "imcs21-train-0005": "小儿咳嗽"}
    assert {library_disease[eid] for eid, _score in hits} == {"小儿咳嗽"}

    diarrhea = retriever.retrieve(dialogue_text(DIARRHEA), k=1)
    assert diarrhea[0][0] == "imcs21-train-0003"


def test_retrieve_tie_breaks_by_example_id():
    """两样例文本完全相同(分数并列)时按样例 ID 升序,排序确定。"""
    from evals.fewshot import EXAMPLE_ID_PREFIX, BigramTfidfRetriever, FewShotExample

    twin_a = FewShotExample(
        example_id=f"{EXAMPLE_ID_PREFIX}-0009", source_id="9109", disease="小儿便秘",
        segments=({"speaker": "医生", "text": "孩子大便干吗？"},),
        draft={key: None for key in DRAFT_FIELD_KEYS},
    )
    twin_b = FewShotExample(
        example_id=f"{EXAMPLE_ID_PREFIX}-0002", source_id="9102", disease="小儿便秘",
        segments=({"speaker": "医生", "text": "孩子大便干吗？"},),
        draft={key: None for key in DRAFT_FIELD_KEYS},
    )
    retriever = BigramTfidfRetriever([twin_a, twin_b])

    hits = retriever.retrieve("孩子大便干吗？", k=2)

    assert [eid for eid, _score in hits] == [f"{EXAMPLE_ID_PREFIX}-0002", f"{EXAMPLE_ID_PREFIX}-0009"]


def test_retrieve_caps_at_k_and_handles_empty_library():
    from evals.fewshot import BigramTfidfRetriever

    retriever = make_retriever()
    assert len(retriever.retrieve(dialogue_text(DIARRHEA), k=2)) == 2
    empty = BigramTfidfRetriever([])
    assert empty.retrieve(dialogue_text(DIARRHEA), k=3) == []


# ---------- 切片 3:few-shot 臂位包装传输层 ----------


class FakeResponse:
    def __init__(self, content: str):
        self.message = type("Message", (), {"content": content})()


class RecordingTransport:
    def __init__(self, content: str):
        self.content = content
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse(self.content)


def model_payload() -> dict:
    payload = {key: None for key in DRAFT_FIELD_KEYS}
    payload["chief_complaint"] = {"text": "咳嗽1周", "anchor_segment_ids": [2]}
    return payload


def make_arm(inner=None, k=3):
    from evals.fewshot import FewShotTransport, load_example_library

    payload = build_mini_library()
    path = Path(__file__).parent / "_fewshot_tmp_library.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    try:
        library = load_example_library(path)
    finally:
        path.unlink()
    transport = FewShotTransport(
        retriever=library.build_retriever(), library=library, k=k,
        base_url="http://ollama.test:11434", inner=inner,
    )
    return transport


def base_kwargs() -> dict:
    """OllamaExtractor 发出的 baseline 请求形态(system+user,组合A)。"""
    return {
        "model": "qwen3.6:35b-a3b",
        "messages": [
            {"role": "system", "content": "你是门诊病历抽取引擎……输出 JSON Schema 如下:{…}"},
            {"role": "user", "content": "请从以下带编号的问诊转写分段中抽取病历初稿：\n[1] 医生: 哪里不舒服？\n[2] 患者: 咳嗽一周了。"},
        ],
        "format": {"type": "object"},
        "options": {"temperature": 0},
    }


def current_segments() -> list[TranscriptSegmentWithId]:
    return [
        TranscriptSegmentWithId(id=1, speaker="医生", start_ms=0, end_ms=1000, text="孩子哪里不舒服？"),
        TranscriptSegmentWithId(id=2, speaker="患者", start_ms=1000, end_ms=4000,
                                text="咳嗽四天了，晚上咳得厉害，有白痰。"),
        TranscriptSegmentWithId(id=3, speaker="医生", start_ms=4000, end_ms=6000,
                                text="先对症止咳，多饮水。"),
    ]


def test_transport_injects_example_turns_between_system_and_user():
    inner = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    transport = make_arm(inner=inner, k=3)
    kwargs = base_kwargs()
    transport.set_context(current_segments())

    transport(**kwargs)

    sent = inner.calls[0]
    # 与 baseline 的唯一差异维度 = 注入的样例消息:model/format/options 逐字不动,
    # system 与真实 user 消息逐字节同构,样例对插在两者之间
    assert sent["model"] == base_kwargs()["model"]
    assert sent["format"] == base_kwargs()["format"]
    assert sent["options"] == base_kwargs()["options"]
    assert "think" not in sent
    messages = sent["messages"]
    assert len(messages) == 2 + 2 * 3
    assert messages[0] == base_kwargs()["messages"][0]
    assert messages[-1] == base_kwargs()["messages"][1]
    example_messages = messages[1:-1]
    assert [m["role"] for m in example_messages] == ["user", "assistant"] * 3
    # 样例 user 消息带示例标记与独立分段编号说明;assistant 消息是 8 字段 JSON
    first_user = example_messages[0]["content"]
    assert first_user.startswith("【示例 1/3")
    assert "仅在本示例内有效" in first_user
    assert "[1] 医生:" in first_user
    assistant = json.loads(example_messages[1]["content"])
    assert list(assistant) == list(DRAFT_FIELD_KEYS)
    # 外部传入的 kwargs 不被原地污染
    assert kwargs == base_kwargs()


def test_transport_records_selection_snapshot():
    inner = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    transport = make_arm(inner=inner, k=3)
    transport.set_context(current_segments())

    transport(**base_kwargs())

    snapshot = transport.snapshot()
    assert snapshot is not None and snapshot["injected"] is True
    assert snapshot["k"] == 3
    assert len(snapshot["example_ids"]) == 3
    assert snapshot["example_ids"][0] == "imcs21-train-0001"  # 同病种样例居首
    assert snapshot["query_segment_count"] == 3
    assert transport.describe()["k"] == 3
    assert transport.describe()["example_count"] == 5


def test_transport_without_context_passes_through_unchanged():
    inner = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    transport = make_arm(inner=inner)  # 未 set_context:不做注入,不炸

    transport(**base_kwargs())

    assert inner.calls[0] == base_kwargs()  # 逐字透传(baseline 形态)
    assert transport.snapshot() is None


def test_transport_reset_clears_context_and_selection():
    inner = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    transport = make_arm(inner=inner)
    transport.set_context(current_segments())
    transport(**base_kwargs())
    assert transport.snapshot() is not None

    transport.reset()
    transport(**base_kwargs())

    assert inner.calls[1] == base_kwargs()
    assert transport.snapshot() is None


def test_fewshot_extractor_sets_context_through_real_extractor():
    """接线点:FewShotExtractor.extract 把当前分段交给传输层,再委托 OllamaExtractor。"""
    from app.ollama_extractor import OllamaExtractor
    from evals.fewshot import FewShotExtractor

    inner = RecordingTransport(json.dumps(model_payload(), ensure_ascii=False))
    transport = make_arm(inner=inner)
    extractor = FewShotExtractor(
        OllamaExtractor(model="qwen3.6:35b-a3b", base_url="http://ollama.test:11434",
                        transport=transport),
        transport,
    )

    draft = extractor.extract(current_segments())

    assert draft.fields["chief_complaint"] is not None
    sent = inner.calls[0]
    assert len(sent["messages"]) == 2 + 2 * 3  # 已注入
    assert transport.snapshot()["query_segment_count"] == 3
    # 属性转发(锚点剔除计数经 TimingExtractor 读取的路径)
    assert extractor.dropped_anchor_field_count == 0


# ---------- 切片 4:evals.run 接线(--fewshot 臂) ----------


def write_script(scripts_dir: Path, name: str) -> Path:
    """查询样本:咳嗽对话(与库内样例同病种但不同文,检索得到的样例原文不落产物)。"""
    segments = [
        ("医生", "孩子怎么了？"),
        ("患者", "咳嗽五天了，有白痰，晚上咳得厉害。"),
        ("医生", "发烧吗？"),
        ("患者", "不发烧，精神还好。"),
    ]
    scripts_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": name,
        "source_id": "00000001",
        "disease": "小儿咳嗽",
        "segments": [{"speaker": speaker, "text": text} for speaker, text in segments],
    }
    path = scripts_dir / f"{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def make_client(tmp_path, scripts_dir, extractor) -> TestClient:
    config = AppConfig(db_path=tmp_path / "eval.db", audio_dir=tmp_path / "audio")
    return TestClient(create_eval_app(config, scripts_dir, extractor))


def test_run_sample_records_fewshot_selection(tmp_path):
    """逐样本产物记录用到的样例 ID 与统计(只记 ID,不复制样例原文)。"""
    from app.ollama_extractor import OllamaExtractor
    from evals.fewshot import FewShotExtractor

    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0001")
    transport = make_arm(inner=RecordingTransport(
        json.dumps(model_payload(), ensure_ascii=False)))
    timing = TimingExtractor(FewShotExtractor(
        OllamaExtractor(model="qwen3.6:35b-a3b", transport=transport), transport))
    meta = RunMeta(run_id="run-fewshot", impl="ollama", model="qwen3.6:35b-a3b",
                   base_url="http://ollama.test:11434")

    with make_client(tmp_path, scripts_dir, timing) as client:
        product = run_sample(client, script, run_meta=meta, timing=timing, fewshot=transport)

    assert product["status"] == "draft_ready"
    fewshot = product["fewshot"]
    assert fewshot["example_ids"][0] == "imcs21-train-0001"
    assert fewshot["k"] == 3 and fewshot["injected"] is True
    assert fewshot["query_segment_count"] == 4
    # 只记 ID 与统计量:检索到的样例对话原文不进 run 产物(ADR-0009)
    product_text = json.dumps(product, ensure_ascii=False)
    assert "以前吃青霉素起过皮疹" not in product_text  # COUGH_B(样例)独有句
    assert "考虑消化不良" not in product_text  # DYSPEPSIA(样例)独有句


def test_run_sample_without_monitor_keeps_baseline_shape(tmp_path):
    scripts_dir = tmp_path / "scripts"
    script = write_script(scripts_dir, "imcs21-dev-0001")
    timing = TimingExtractor(FakeExtractor())

    with make_client(tmp_path, scripts_dir, timing) as client:
        product = run_sample(client, script, run_meta=RunMeta(
            run_id="run-plain", impl="fake", model=None, base_url=None), timing=timing)

    assert product["status"] == "draft_ready"
    assert "fewshot" not in product  # 非臂运行产物形态与 baseline 完全一致


def test_run_batch_manifest_records_fewshot_arm(tmp_path):
    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    transport = make_arm()

    manifest = run_batch(
        scripts_dir=scripts_dir,
        gold_dir=None,
        out_root=tmp_path / "runs",
        extractor=FakeExtractor(),
        impl="fake",
        fewshot=transport,
    )

    assert manifest["fewshot"]["k"] == 3
    assert manifest["fewshot"]["example_count"] == 5
    run_json = json.loads((tmp_path / "runs" / manifest["run_id"] / "run.json").read_text(
        encoding="utf-8"))
    assert run_json["fewshot"]["example_count"] == 5


def test_main_rejects_fewshot_with_fake_impl(tmp_path):
    import evals.run as run_mod

    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    with pytest.raises(SystemExit) as excinfo:
        run_mod.main([
            "--impl", "fake", "--fewshot",
            "--scripts-dir", str(scripts_dir), "--out", str(tmp_path / "runs"),
        ])
    assert excinfo.value.code == 2


def test_main_fewshot_assembles_arm_extractor(tmp_path, monkeypatch):
    import evals.run as run_mod
    from evals.fewshot import FewShotExtractor, FewShotTransport, save_library

    scripts_dir = tmp_path / "scripts"
    write_script(scripts_dir, "imcs21-dev-0001")
    library_path = tmp_path / "fewshot-library.json"
    save_library(build_mini_library(), library_path)

    captured: dict = {}

    def fake_run_batch(**kwargs):
        captured.update(kwargs)
        return {"run_id": kwargs.get("run_id"), "sample_count": 0, "samples": []}

    monkeypatch.setattr(run_mod, "run_batch", fake_run_batch)

    run_mod.main([
        "--impl", "ollama", "--model", "qwen3.6:35b-a3b",
        "--fewshot", str(library_path), "--fewshot-k", "2",
        "--scripts-dir", str(scripts_dir), "--out", str(tmp_path / "runs"),
        "--run-id", "fewshot-test",
    ])

    assert isinstance(captured["extractor"], FewShotExtractor)
    assert isinstance(captured["fewshot"], FewShotTransport)
    assert captured["fewshot"].k == 2
    assert captured["impl"] == "ollama" and captured["model"] == "qwen3.6:35b-a3b"

    # 裸 --fewshot(不带值)解析到默认样例库路径(回归:const 空串不得被误当路径 ".")
    monkeypatch.setattr("evals.fewshot.DEFAULT_LIBRARY_PATH", library_path)
    run_mod.main([
        "--impl", "ollama", "--model", "qwen3.6:35b-a3b", "--fewshot",
        "--scripts-dir", str(scripts_dir), "--out", str(tmp_path / "runs"),
        "--run-id", "fewshot-default-path",
    ])
    assert isinstance(captured["extractor"], FewShotExtractor)
    assert captured["fewshot"].library.example_count == 5


# ---------- 切片 5:evals.fewshot CLI(build / retrieve) ----------


def write_mini_train(tmp_path: Path) -> Path:
    path = tmp_path / "train.json"
    path.write_text(json.dumps(mini_records(), ensure_ascii=False), encoding="utf-8")
    return path


def test_cli_build_writes_library(tmp_path, capsys):
    import evals.fewshot as fewshot_mod

    train = write_mini_train(tmp_path)
    out = tmp_path / "fewshot-library.json"

    fewshot_mod.main(["build", "--train-json", str(train), "--out", str(out)])

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["example_count"] == 5
    assert payload["stats"]["total"] == 5
    stdout = capsys.readouterr().out
    assert "5" in stdout and str(out) in stdout


def test_cli_retrieve_prints_ids_without_transcript_text(tmp_path, capsys):
    import evals.fewshot as fewshot_mod

    library_path = tmp_path / "fewshot-library.json"
    fewshot_mod.main(["build", "--train-json", str(write_mini_train(tmp_path)),
                      "--out", str(library_path)])
    script = tmp_path / "imcs21-dev-0001.json"
    script.write_text(json.dumps({
        "id": "imcs21-dev-0001", "disease": "小儿咳嗽",
        "segments": [{"speaker": seg["speaker"], "text": seg["sentence"]}
                     for seg in COUGH_A["dialogue"]],
    }, ensure_ascii=False), encoding="utf-8")
    capsys.readouterr()

    fewshot_mod.main(["retrieve", "--library", str(library_path), "--script", str(script),
                      "--k", "3"])

    stdout = capsys.readouterr().out
    assert "imcs21-train-0001" in stdout
    # 冒烟输出零数据集原文:不打印检索到的样例对话内容
    assert "上呼吸道感染" not in stdout
