"""表单编辑与定稿测试（主缝：HTTP API，注入假 Transcriber 与假 Extractor）。

覆盖：字段级编辑（工作副本更新、初稿快照不变）、手填未提及字段、置空删行、
患者信息手填、保存定稿、定稿后查看与初稿的差异、删除清理新表。
"""

from __future__ import annotations

import sqlite3

from conftest import wait_for_status
from test_consultations_api import wav_bytes
from test_draft_api import GatedExtractor


def upload_and_wait_draft(client) -> str:
    """上传一段问诊录音并等待初稿就绪，返回问诊 ID。"""
    upload = client.post(
        "/api/consultations",
        files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
    )
    cid = upload.json()["id"]
    wait_for_status(client, cid, {"draft_ready"})
    return cid


def edit_field(client, cid: str, field_key: str, text: str):
    return client.put(
        f"/api/consultations/{cid}/draft-fields/{field_key}",
        json={"text": text},
    )


def detail(client, cid: str) -> dict:
    return client.get(f"/api/consultations/{cid}").json()


def test_edit_field_updates_working_copy_but_keeps_snapshot(make_client):
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        original = detail(client, cid)["draft"]["chief_complaint"]

        resp = edit_field(client, cid, "chief_complaint", "咳嗽一周，加重两天")

        assert resp.status_code == 200
        body = detail(client, cid)
        # 当前工作副本（表单内容）已更新，锚点保留原抽取依据
        assert body["working_draft"]["chief_complaint"]["text"] == "咳嗽一周，加重两天"
        assert (
            body["working_draft"]["chief_complaint"]["anchor_segment_ids"]
            == original["anchor_segment_ids"]
        )
        # 初稿快照（系统首次生成内容）保持不变
        assert body["draft"]["chief_complaint"] == original
        # 未编辑的其他字段工作副本与初稿一致
        assert body["working_draft"]["past_history"] == body["draft"]["past_history"]


def test_fill_unmentioned_field_and_clear_field(make_client):
    with make_client() as client:
        cid = upload_and_wait_draft(client)

        # 手填一个对话未提及的字段（无转写依据，锚点为空）
        resp = edit_field(client, cid, "past_history", "高血压病史5年")
        assert resp.status_code == 200
        body = detail(client, cid)
        assert body["working_draft"]["past_history"] == {
            "text": "高血压病史5年",
            "anchor_segment_ids": [],
        }
        assert body["draft"]["past_history"] is None  # 快照仍为"对话未提及"

        # 空文本清空已抽取的字段：恢复"对话未提及"，快照不受影响
        resp = edit_field(client, cid, "chief_complaint", "   ")
        assert resp.status_code == 200
        body = detail(client, cid)
        assert body["working_draft"]["chief_complaint"] is None
        assert body["draft"]["chief_complaint"] is not None


def test_edit_rejected_outside_draft_ready(make_client):
    # 字段键不属于 8 个病历字段 → 404
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        resp = client.put(
            f"/api/consultations/{cid}/draft-fields/not_a_field", json={"text": "x"}
        )
        assert resp.status_code == 404
        assert "未知的病历字段" in resp.json()["detail"]

    # 初稿未就绪（还在抽取中）→ 409
    gated = GatedExtractor()
    with make_client(extractor=gated) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]
        wait_for_status(client, cid, {"extracting"})

        # 抽取假件仍阻塞在 extract 中，状态稳定停在 extracting，PUT 必得 409；
        # （先 PUT 后 release——先放行会让状态推进到 draft_ready，PUT 变 200）
        resp = client.put(
            f"/api/consultations/{cid}/draft-fields/chief_complaint",
            json={"text": "改一改"},
        )
        assert resp.status_code == 409
        assert "初稿" in resp.json()["detail"] or "draft_ready" in resp.json()["detail"]
        gated.release.set()

    # 问诊不存在 → 404
    with make_client() as client:
        resp = client.put(
            "/api/consultations/not-exist/draft-fields/chief_complaint",
            json={"text": "改一改"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "问诊不存在"


def test_patient_info_saved_and_returned_with_consultation(make_client):
    with make_client() as client:
        cid = upload_and_wait_draft(client)

        # 未填写时患者信息为空（不参与抽取，纯手填）
        assert detail(client, cid)["patient"] == {"name": None, "gender": None, "age": None}

        resp = client.put(
            f"/api/consultations/{cid}/patient",
            json={"name": "张三", "gender": "男", "age": "35"},
        )

        assert resp.status_code == 200
        assert resp.json() == {"name": "张三", "gender": "男", "age": "35"}
        # 患者信息随问诊详情返回
        assert detail(client, cid)["patient"] == {"name": "张三", "gender": "男", "age": "35"}

        # 整体更新：空字符串视为未填写
        resp = client.put(
            f"/api/consultations/{cid}/patient",
            json={"name": "李四", "gender": "女", "age": "  "},
        )
        assert resp.json() == {"name": "李四", "gender": "女", "age": None}
        assert detail(client, cid)["patient"] == {"name": "李四", "gender": "女", "age": None}


def test_patient_info_unknown_consultation_404(make_client):
    with make_client() as client:
        resp = client.put(
            "/api/consultations/not-exist/patient",
            json={"name": "张三", "gender": "男", "age": "35"},
        )
        assert resp.status_code == 404
        assert resp.json()["detail"] == "问诊不存在"


def test_patient_info_locked_after_finalize(make_client):
    """定稿后患者信息随定稿锁定（会进入导出 PDF），不可再修改 → 409。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        client.put(
            f"/api/consultations/{cid}/patient",
            json={"name": "张三", "gender": "男", "age": "35"},
        )
        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200

        resp = client.put(
            f"/api/consultations/{cid}/patient",
            json={"name": "李四", "gender": "女", "age": "28"},
        )

        assert resp.status_code == 409
        assert "定稿" in resp.json()["detail"]
        # 定稿内容不受影响，患者信息保持定稿前的值
        assert detail(client, cid)["patient"] == {"name": "张三", "gender": "男", "age": "35"}


def test_full_chain_edit_save_edit_again_finalize_and_diff(make_client):
    """完整链路：编辑 → 保存 → 再编辑 → 定稿 → 差异（ticket #5 验收主路径）。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        snapshot = detail(client, cid)["draft"]

        # 第一次编辑：修改主诉
        assert edit_field(client, cid, "chief_complaint", "咳嗽一周").status_code == 200
        # 再编辑：手填对话未提及的既往史
        assert edit_field(client, cid, "past_history", "高血压病史5年").status_code == 200
        # 反复编辑：主诉再次修改，覆盖前一次
        assert (
            edit_field(client, cid, "chief_complaint", "咳嗽一周，加重两天").status_code == 200
        )

        resp = client.post(f"/api/consultations/{cid}/finalize")
        assert resp.status_code == 200

        body = detail(client, cid)
        # 定稿状态与定稿内容（= 最终编辑结果）
        assert body["status"] == "finalized"
        assert body["final"]["chief_complaint"]["text"] == "咳嗽一周，加重两天"
        assert body["final"]["past_history"]["text"] == "高血压病史5年"
        # 定稿保留锚点（编辑字段沿用原抽取依据，手填字段无锚点）
        assert (
            body["final"]["chief_complaint"]["anchor_segment_ids"]
            == snapshot["chief_complaint"]["anchor_segment_ids"]
        )
        assert body["final"]["past_history"]["anchor_segment_ids"] == []
        # 初稿快照在反复编辑与定稿之后仍与首次生成时一致
        assert body["draft"] == snapshot

        # 字段级差异：只列真正改动的字段，给出改前/改后
        diff = client.get(f"/api/consultations/{cid}/diff").json()
        changed = {c["field_key"]: c for c in diff["changes"]}
        assert set(changed) == {"chief_complaint", "past_history"}
        assert changed["chief_complaint"] == {
            "field_key": "chief_complaint",
            "draft_text": snapshot["chief_complaint"]["text"],
            "final_text": "咳嗽一周，加重两天",
        }
        # 快照里未提及、医生手填的字段也算改动（null → 文本）
        assert changed["past_history"]["draft_text"] is None
        assert changed["past_history"]["final_text"] == "高血压病史5年"


def test_finalize_gating_and_edit_locked_after_finalize(make_client):
    gated = GatedExtractor()
    with make_client(extractor=gated) as client:
        upload = client.post(
            "/api/consultations",
            files={"file": ("问诊.wav", wav_bytes(), "audio/wav")},
        )
        cid = upload.json()["id"]

        # 初稿未就绪时定稿 → 409
        wait_for_status(client, cid, {"extracting"})
        resp = client.post(f"/api/consultations/{cid}/finalize")
        assert resp.status_code == 409
        gated.release.set()
        wait_for_status(client, cid, {"draft_ready"})

        # 定稿前差异查询 → 409（差异是"初稿 vs 定稿"）
        resp = client.get(f"/api/consultations/{cid}/diff")
        assert resp.status_code == 409

        # 初稿就绪后定稿成功
        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200
        assert detail(client, cid)["status"] == "finalized"

        # 重复定稿 → 409；定稿后编辑字段 → 409；差异此时可查
        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 409
        resp = edit_field(client, cid, "chief_complaint", "定稿后偷改")
        assert resp.status_code == 409
        assert client.get(f"/api/consultations/{cid}/diff").status_code == 200

    # 不存在的问诊 → 404
    with make_client() as client:
        assert client.post("/api/consultations/not-exist/finalize").status_code == 404
        assert client.get("/api/consultations/not-exist/diff").status_code == 404


def test_diff_lists_only_genuinely_changed_fields(make_client):
    """差异只包含文本真正变化的字段；只改了一个字段就只列一个。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        edit_field(client, cid, "diagnosis", "急性上呼吸道感染")
        client.post(f"/api/consultations/{cid}/finalize")

        diff = client.get(f"/api/consultations/{cid}/diff").json()

        assert [c["field_key"] for c in diff["changes"]] == ["diagnosis"]
        assert diff["changes"][0]["draft_text"] is None
        assert diff["changes"][0]["final_text"] == "急性上呼吸道感染"


def test_delete_cleans_edit_and_final_tables(make_client, tmp_path):
    """删除问诊时，工作副本表与定稿表（本票新增的关联表）一并被清理。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        edit_field(client, cid, "past_history", "高血压病史5年")
        client.put(
            f"/api/consultations/{cid}/patient",
            json={"name": "张三", "gender": "男", "age": "35"},
        )
        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200

        assert client.delete(f"/api/consultations/{cid}").status_code == 204

    conn = sqlite3.connect(tmp_path / "med-scribe-test.db")
    try:
        for table in (
            "consultations",
            "draft_fields",
            "draft_working_fields",
            "final_fields",
        ):
            assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    finally:
        conn.close()


# ---------- HTTP 契约冻结（#37）：404/409 行为与报错口径逐字节不变 ----------


def _request(client, method: str, path: str, json_body):
    if json_body is None:
        return getattr(client, method)(path)
    return getattr(client, method)(path, json=json_body)


def test_http_contract_404_wording_frozen(make_client):
    """五条问诊路由对不存在的问诊统一 404，报错原文「问诊不存在」。"""
    cases = [
        ("put", "/api/consultations/not-exist/draft-fields/chief_complaint", {"text": "x"}),
        ("put", "/api/consultations/not-exist/patient", {"name": "张三"}),
        ("post", "/api/consultations/not-exist/finalize", None),
        ("get", "/api/consultations/not-exist/diff", None),
        ("get", "/api/consultations/not-exist/export.pdf", None),
    ]
    with make_client() as client:
        for method, path, json_body in cases:
            resp = _request(client, method, path, json_body)
            assert resp.status_code == 404, (method, path)
            assert resp.json()["detail"] == "问诊不存在", (method, path)


def test_http_contract_409_wording_frozen(make_client):
    """五条路由状态不符统一 409，报错原文逐字节冻结（映射收敛前后不变）。"""
    with make_client() as client:
        cid = upload_and_wait_draft(client)
        before_finalize = [
            (
                "get",
                f"/api/consultations/{cid}/diff",
                None,
                "问诊当前状态为 draft_ready，查看初稿与定稿的差异仅在 finalized 状态下允许",
            ),
            (
                "get",
                f"/api/consultations/{cid}/export.pdf",
                None,
                "问诊当前状态为 draft_ready，导出 PDF 仅在 finalized 状态下允许",
            ),
        ]
        for method, path, json_body, wording in before_finalize:
            resp = _request(client, method, path, json_body)
            assert resp.status_code == 409, path
            assert resp.json()["detail"] == wording, path

        assert client.post(f"/api/consultations/{cid}/finalize").status_code == 200
        after_finalize = [
            (
                "put",
                f"/api/consultations/{cid}/draft-fields/chief_complaint",
                {"text": "定稿后偷改"},
                "问诊当前状态为 finalized，编辑病历字段仅在 draft_ready 状态下允许",
            ),
            (
                "put",
                f"/api/consultations/{cid}/patient",
                {"name": "李四"},
                "问诊当前状态为 finalized，修改患者信息仅在定稿前允许",
            ),
            (
                "post",
                f"/api/consultations/{cid}/finalize",
                None,
                "问诊当前状态为 finalized，保存定稿仅在 draft_ready 状态下允许",
            ),
        ]
        for method, path, json_body, wording in after_finalize:
            resp = _request(client, method, path, json_body)
            assert resp.status_code == 409, path
            assert resp.json()["detail"] == wording, path
