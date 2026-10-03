"""问诊终态轮询助手（一份，#37）：评测 harness 与测试助手共用的轮询内核。

轮询「GET /api/consultations/{id}」的 status 直到进入给定集合。超时返回
(最后详情, False) 而非抛错——失败语义由调用方裁决：跑批（evals.run）记
timeout 产物继续下一样本，测试侧（tests/conftest.wait_for_status）直接 fail。
终态集合本身一处裁决于 db（PIPELINE_TERMINAL_STATUSES，自合法迁移表推导）。
"""

from __future__ import annotations

import time
from collections.abc import Iterable


def poll_consultation_status(
    client, consultation_id: str, *, statuses: Iterable[str], interval_s: float, timeout_s: float
) -> tuple[dict, bool]:
    """轮询问诊详情直到状态进入 statuses；返回 (最后详情, 是否到达)。"""
    deadline = time.monotonic() + timeout_s
    detail = client.get(f"/api/consultations/{consultation_id}").json()
    while detail["status"] not in statuses:
        if time.monotonic() >= deadline:
            return detail, False
        time.sleep(interval_s)
        detail = client.get(f"/api/consultations/{consultation_id}").json()
    return detail, True
