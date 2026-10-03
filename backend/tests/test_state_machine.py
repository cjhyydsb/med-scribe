"""问诊状态机持有者测试（#37）：迁移合法性、终态判定、可见性一处裁决。

非法迁移的断言经迁移 interface（is_legal_transition / legal_transitions），
不触 db 私有态；定稿经统一迁移入口的行为等价（KeyError/InvalidStatusError
报错口径逐字节不变）；HTTP 层的 404/409 契约冻结见 test_edit_and_finalize。
"""

from __future__ import annotations

from pathlib import Path

import pytest

import app.db
import app.routes
from app.consultation import ConsultationStatus
from app.db import (
    DRAFT_VISIBLE_STATUSES,
    FINAL_VISIBLE_STATUSES,
    Database,
    InvalidStatusError,
    PIPELINE_TERMINAL_STATUSES,
    is_legal_transition,
    legal_transitions,
)
from app.extraction import Draft


def make_db(tmp_path) -> Database:
    db = Database(tmp_path / "state-machine-test.db")
    db.init_schema()
    return db


def insert_consultation(db: Database, cid: str = "c1") -> str:
    return db.insert_consultation(
        consultation_id=cid,
        audio_file_name="问诊.wav",
        audio_path=Path("/tmp/问诊.wav"),
    )["id"]


def drive_to_draft_ready(db: Database, cid: str) -> None:
    """直接经 Database 公开方法把问诊推进到 draft_ready（不经 HTTP/后台任务）。"""
    db.mark_transcribing(cid)
    db.finish_transcription(cid, [])
    db.mark_extracting(cid)
    db.save_draft(cid, Draft.empty())


# ---------- 迁移合法性：一处数据化定义，非法迁移经 interface 断言 ----------


def test_legal_transitions_table_matches_state_machine():
    """合法迁移表（唯一数据定义）恰为状态机七条边：主链五步 + 两条失败边 + 定稿边。"""
    assert set(legal_transitions()) == {
        (ConsultationStatus.PENDING, ConsultationStatus.TRANSCRIBING),
        (ConsultationStatus.TRANSCRIBING, ConsultationStatus.TRANSCRIBED),
        (ConsultationStatus.TRANSCRIBING, ConsultationStatus.FAILED),
        (ConsultationStatus.TRANSCRIBED, ConsultationStatus.EXTRACTING),
        (ConsultationStatus.EXTRACTING, ConsultationStatus.DRAFT_READY),
        (ConsultationStatus.EXTRACTING, ConsultationStatus.FAILED),
        (ConsultationStatus.DRAFT_READY, ConsultationStatus.FINALIZED),
    }


def test_table_pairs_pass_legality_interface():
    for from_status, to_status in legal_transitions():
        assert is_legal_transition(from_status, to_status) is True


@pytest.mark.parametrize(
    "from_status,to_status",
    [
        # 跳步：越过中间环节直达下游
        (ConsultationStatus.PENDING, ConsultationStatus.TRANSCRIBED),
        (ConsultationStatus.PENDING, ConsultationStatus.DRAFT_READY),
        (ConsultationStatus.PENDING, ConsultationStatus.FINALIZED),
        (ConsultationStatus.TRANSCRIBED, ConsultationStatus.DRAFT_READY),
        (ConsultationStatus.DRAFT_READY, ConsultationStatus.FAILED),
        # 逆行：沿主链倒退
        (ConsultationStatus.TRANSCRIBED, ConsultationStatus.TRANSCRIBING),
        (ConsultationStatus.DRAFT_READY, ConsultationStatus.EXTRACTING),
        (ConsultationStatus.FINALIZED, ConsultationStatus.DRAFT_READY),
        # 终态出边：finalized 与 failed 不再迁移
        (ConsultationStatus.FINALIZED, ConsultationStatus.FAILED),
        (ConsultationStatus.FAILED, ConsultationStatus.PENDING),
        (ConsultationStatus.FAILED, ConsultationStatus.DRAFT_READY),
        # 自环
        (ConsultationStatus.PENDING, ConsultationStatus.PENDING),
        (ConsultationStatus.DRAFT_READY, ConsultationStatus.DRAFT_READY),
    ],
)
def test_illegal_transition_pairs_rejected_via_interface(from_status, to_status):
    """非法迁移经迁移 interface 断言为不合法（表外组合一律 False）。"""
    assert is_legal_transition(from_status, to_status) is False


# ---------- 终态判定：一处裁决（自迁移表推导） ----------


def test_pipeline_terminal_statuses_derived_from_table():
    """管线终态 = 后台自动流转无法再前进的状态：draft_ready（等医生定稿）+ failed（吸收态）。

    评测轮询与测试等待「等到停」共用此口径，不再各自声明。
    """
    assert PIPELINE_TERMINAL_STATUSES == frozenset({"draft_ready", "failed"})


def test_no_outgoing_edge_statuses_are_exactly_finalized_and_failed():
    """无出边状态恰为 finalized / failed，且对任意目标都不合法（终态判定自洽）。"""
    sources = {src for src, _dst in legal_transitions()}
    all_statuses = set(ConsultationStatus)
    assert all_statuses - sources == {
        ConsultationStatus.FINALIZED,
        ConsultationStatus.FAILED,
    }
    for status in all_statuses - sources:
        assert all(not is_legal_transition(status, to) for to in ConsultationStatus)


# ---------- 状态可见性：一处裁决 ----------


def test_payload_visibility_adjudicated_once():
    """可见性一处裁决：初稿/工作副本在 draft_ready+finalized 可见，定稿仅 finalized。"""
    assert DRAFT_VISIBLE_STATUSES == frozenset({"draft_ready", "finalized"})
    assert FINAL_VISIBLE_STATUSES == frozenset({"finalized"})
    # 定稿可见 ⇒ 初稿快照与工作副本同时可见（定稿与初稿一同留存用于对比）
    assert FINAL_VISIBLE_STATUSES <= DRAFT_VISIBLE_STATUSES


# ---------- 定稿经统一迁移入口：行为等价 ----------


def test_finalize_missing_consultation_raises_key_error(tmp_path):
    db = make_db(tmp_path)
    with pytest.raises(KeyError):
        db.finalize_consultation("not-exist")


def test_finalize_outside_draft_ready_rejects_with_frozen_wording(tmp_path):
    """非 draft_ready 定稿 → InvalidStatusError（409 口径），报错原文不变。"""
    db = make_db(tmp_path)
    cid = insert_consultation(db)  # pending
    with pytest.raises(InvalidStatusError) as excinfo:
        db.finalize_consultation(cid)
    assert str(excinfo.value) == "问诊当前状态为 pending，保存定稿仅在 draft_ready 状态下允许"
    assert db.get_consultation(cid)["status"] == "pending"  # 拒绝后状态不变


def test_finalize_from_draft_ready_freezes_working_copy(tmp_path):
    db = make_db(tmp_path)
    cid = insert_consultation(db)
    drive_to_draft_ready(db, cid)
    db.finalize_consultation(cid)
    record = db.get_consultation(cid)
    assert record["status"] == "finalized"
    assert record["final"] is not None  # 定稿载荷在 finalized 态可见


def test_background_transition_from_wrong_state_raises_runtime_error(tmp_path):
    """后台迁移自错误状态：条件更新不命中 → RuntimeError（并发改走口径）。"""
    db = make_db(tmp_path)
    cid = insert_consultation(db)
    db.mark_transcribing(cid)  # pending → transcribing
    with pytest.raises(RuntimeError, match="不处于 pending 状态，无法开始转写"):
        db.mark_transcribing(cid)  # 重复流转被拒
    assert db.get_consultation(cid)["status"] == "transcribing"


# ---------- 持有者守卫：一处裁决不再回潮成多份 ----------


def test_db_source_has_no_unconditional_status_set():
    """定稿不再绕开统一迁移入口：db 源码中无条件状态 SET（WHERE 只按 id）消失。"""
    source = Path(app.db.__file__).read_text(encoding="utf-8")
    assert '"UPDATE consultations SET status = ? WHERE id = ?"' not in source
    # 状态 UPDATE 只剩统一入口的条件形状
    assert source.count('"UPDATE consultations SET status = ? WHERE id = ? AND status = ?"') == 1


def test_routes_error_mapping_defined_once():
    """routes 的 KeyError→404 / InvalidStatusError→409 映射一处定义，五路径共用。"""
    source = Path(app.routes.__file__).read_text(encoding="utf-8")
    assert source.count("except KeyError") == 1
    assert source.count("except InvalidStatusError") == 1
