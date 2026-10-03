"""共享测试夹具：手写小型 run 目录（跑批产物形态）——票 #33 收敛三份手抄母版。

test_eval_score / test_eval_score_semantic / test_eval_verify_gate 此前各自手抄
make_product / build_run_dir（逐样本产物 18 键形态 + run.json 清单组装），收敛到
本模块一处，三个测试文件经场景包装取用（repo 惯例：tests 内平级模块互 import）：

- 假件场景（FAKE_RUN_META）：第一口径评分母版（run-test，无模型）
- 真件场景（OLLAMA_RUN_META）：语义评分/核验门母版（35B 模型配置，两分段转写；
  核验门夹具改 run_id 为 run-gatetest）

产物键集与 evals.run_dir.PRODUCT_KEYS 对齐（make_product 内建相等性断言：
落盘格式冻结，写侧或夹具改键先红）。fill_derived=True 时按真实跑批产物同形
填 contract / fabrication_check / anchor_stats（核验门夹具形态：源 run 的派生
块已填好），派生块经 evals.run_dir 的三个派生视图产出。
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.run_dir import (
    PRODUCT_KEYS,
    anchor_stats_view,
    build_fabrication_check,
    check_contract,
)

#: 假件场景运行元信息（第一口径评分母版）。
FAKE_RUN_META = {"run_id": "run-test", "impl": "fake", "model": None, "base_url": None}

#: 真件场景运行元信息（语义评分母版；核验门夹具改 run_id 为 run-gatetest）。
OLLAMA_RUN_META = {
    "run_id": "run-v2test",
    "impl": "ollama",
    "model": "qwen3.6:35b-a3b",
    "base_url": "http://127.0.0.1:11434",
}

#: 真件场景默认转写（两分段：医生问诊 + 患者主诉；判定层/核验层 prompt 的
#: 断言引用其原文，改动会破坏 mock 传输测试的 prompt 检查）。
DEFAULT_SEGMENTS = [
    {"id": 1, "speaker": "医生", "start_ms": 0, "end_ms": 10, "text": "孩子怎么不舒服？"},
    {"id": 2, "speaker": "患者", "start_ms": 10, "end_ms": 30,
     "text": "又吐又泻了三天，晚上厉害，还有点发烧。"},
]


def dump(path: Path, payload: dict) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def value(text: str, anchors: list[int] | None = None) -> dict:
    """初稿字段值（锚点内容与评分无关，占位即可）。"""
    return {"text": text, "anchor_segment_ids": anchors or [1]}


def make_product(
    sample_id: str,
    *,
    draft: dict | None,
    gold_report: dict | None,
    disease: str = "小儿咳嗽",
    status: str = "draft_ready",
    run_meta: dict | None = None,
    segments: list[dict] | None = None,
) -> dict:
    """逐样本产物的最小完整形态（键集与 evals.run.run_sample 对齐 = PRODUCT_KEYS）。"""
    meta = run_meta or FAKE_RUN_META
    product: dict = {
        "sample_id": sample_id,
        "source_id": "00000001",
        "disease": disease,
        "run_id": meta["run_id"],
        "impl": meta["impl"],
        "model": meta["model"],
        "base_url": meta["base_url"],
        "consultation_id": "c1",
        "status": status,
        "error": None if status == "draft_ready" else "初稿生成失败：模型服务不可用",
        "durations_ms": {"upload_to_draft_ready": 1.0},
        "segments": DEFAULT_SEGMENTS if segments is None else segments,
        "draft": draft,
        "contract": None,
        "anchor_stats": None,
        "fabrication_check": [],
        "gold": (
            {"id": sample_id, "source_id": "00000001", "disease": disease, "report": gold_report}
            if gold_report is not None
            else None
        ),
        "first_sample_walk": None,
    }
    assert set(product) == set(PRODUCT_KEYS)  # 键集冻结守卫：夹具改键先红
    return product


def build_run_dir(
    tmp_path: Path,
    products: list[dict],
    *,
    run_meta: dict | None = None,
    run_id: str | None = None,
    fill_derived: bool = False,
) -> Path:
    """把产物列表组装成 run 目录：run.json（枚举入口）+ 逐样本 JSON。

    fill_derived=True 时 draft_ready 样本先按真实跑批产物同形填派生块
    （就地补 contract / fabrication_check / anchor_stats，核验门夹具形态）。
    """
    meta = run_meta or FAKE_RUN_META
    resolved_run_id = run_id if run_id is not None else meta["run_id"]
    run_dir = tmp_path / resolved_run_id
    run_dir.mkdir(parents=True)
    entries = []
    for product in products:
        if fill_derived and product["status"] == "draft_ready" and product["draft"] is not None:
            product["contract"] = check_contract(product["draft"], product["segments"])
            product["fabrication_check"] = build_fabrication_check(
                product["draft"], product["segments"]
            )
            product["anchor_stats"] = anchor_stats_view(product["draft"], product["segments"])
        dump(run_dir / f"{product['sample_id']}.json", product)
        entries.append(
            {
                "sample_id": product["sample_id"],
                "status": product["status"],
                "contract_valid": None,
                "result_file": f"{product['sample_id']}.json",
                "pdf_file": None,
            }
        )
    dump(
        run_dir / "run.json",
        {
            "run_id": resolved_run_id,
            "created_at": "2026-10-02T12:00:00",
            "impl": meta["impl"],
            "model": meta["model"],
            "base_url": meta["base_url"],
            "scripts_dir": "evals/data/scripts",
            "gold_dir": "evals/data/gold",
            "sample_count": len(products),
            "samples": entries,
        },
    )
    return run_dir
