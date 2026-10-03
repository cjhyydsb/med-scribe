"""初稿生成全流程测试（主缝：HTTP API，注入假 Transcriber 与假 Extractor）。

覆盖：上传 → 转写 → 自动抽取 → draft_ready，初稿字段结构、锚点指向真实分段、
未提及字段为空；抽取中间态可见；抽取失败落 failed；锚点不存在时拒绝落库。
"""

from __future__ import annotations

import threading

from app.extraction import DRAFT_FIELD_KEYS, Draft, DraftFieldValue

from conftest import wait_for_status
from test_consultations_api import wav_bytes


class GatedExtractor:
    """测试假件：进入 extract 后阻塞，直到测试放行。"""

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def extract(self, segments):
        self.entered.set()
        self.release.wait(timeout=10)
        return Draft.empty()


class ExplodingExtractor:
    """测试假件：抽取总是抛异常。"""

    def extract(self, segments):
        raise RuntimeError("模型未加载")


class FloatingAnchorExtractor:
    """测试假件：锚点指向不存在的转写分段，违反契约红线。"""

    def extract(self, segments):
        return Draft(
            {
                "chief_complaint": DraftFieldValue(text="咳嗽1周", anchor_segment_ids=(999,)),
                **{key: None for key in DRAFT_FIELD_KEYS if key != "chief_complaint"},
            }
        )


def test_full_flow_transcribes_then_generates_draft(make_client):
    with make_client() as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]

        body = wait_for_status(client, cid, {"draft_ready"})

    # 转写分段带 ID，供锚点引用与前端定位
    segment_ids = {seg["id"] for seg in body["segments"]}
    assert len(body["segments"]) == 5
    assert segment_ids

    # 初稿：恒含 8 个病历字段
    draft = body["draft"]
    assert draft is not None
    assert set(draft) == set(DRAFT_FIELD_KEYS)

    # 非空字段带文本与锚点，锚点指向真实存在的转写分段
    for key, value in draft.items():
        if value is None:
            continue
        assert value["text"]
        assert value["anchor_segment_ids"]
        assert set(value["anchor_segment_ids"]) <= segment_ids

    # 假 Extractor 的确定性输出（新库中示例分段 ID 为 1..5，主诉锚点指向患者咳嗽分段）
    assert draft["chief_complaint"] == {"text": "咳嗽1周，伴低热", "anchor_segment_ids": [2]}
    # 对话未提及的字段为空，不出现编造内容（ADR-0004）
    assert draft["past_history"] is None
    assert draft["allergy_history"] is None
    assert draft["auxiliary_examination"] is None
    assert draft["diagnosis"] is None
    assert draft["treatment_plan"] is None


def test_extracting_state_visible_before_draft_ready(make_client):
    extractor = GatedExtractor()
    with make_client(extractor=extractor) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]

        wait_for_status(client, cid, {"extracting"})
        assert extractor.entered.wait(timeout=5)
        still = client.get(f"/api/consultations/{cid}").json()
        assert still["status"] == "extracting"
        assert still["segments"] != []  # 转写分段已可见
        assert still["draft"] is None  # 初稿未就绪

        extractor.release.set()
        done = wait_for_status(client, cid, {"draft_ready"})

    assert done["draft"] is not None


def test_extractor_failure_sets_failed_with_chinese_message(make_client):
    with make_client(extractor=ExplodingExtractor()) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]

        body = wait_for_status(client, cid, {"failed"})

    assert body["status"] == "failed"
    assert "初稿生成失败" in body["error_message"]
    assert body["draft"] is None


def test_anchor_pointing_to_missing_segment_fails_instead_of_fabricating(make_client):
    with make_client(extractor=FloatingAnchorExtractor()) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]

        body = wait_for_status(client, cid, {"failed"})

    assert body["status"] == "failed"
    assert "锚点" in body["error_message"]
    assert body["draft"] is None
