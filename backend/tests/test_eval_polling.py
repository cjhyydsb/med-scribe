"""终态轮询助手测试（#37）：评测 harness 与测试助手共用的唯一轮询内核。

行为等价三态：已入集合立即返回 / 轮询至入集合 / 超时返回最后详情（不抛错，
由调用方决定口径——跑批记 timeout 产物、测试 fail）。附「轮询循环一份」守卫。
"""

from __future__ import annotations

import time
from pathlib import Path

from evals.polling import poll_consultation_status


class _JsonResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class StubClient:
    """按脚本顺序回放问诊详情状态的假 client（不起 HTTP 服务）。"""

    def __init__(self, statuses: list[str]) -> None:
        self._statuses = list(statuses)
        self.calls = 0

    def get(self, path: str) -> _JsonResponse:
        assert path.startswith("/api/consultations/")
        status = self._statuses[min(self.calls, len(self._statuses) - 1)]
        self.calls += 1
        return _JsonResponse({"id": path.rsplit("/", 1)[-1], "status": status})


def test_returns_immediately_when_already_in_set():
    client = StubClient(["draft_ready"])
    detail, reached = poll_consultation_status(
        client, "c1", statuses={"draft_ready"}, interval_s=0, timeout_s=1.0
    )
    assert reached is True
    assert detail["status"] == "draft_ready"
    assert client.calls == 1  # 已入集合不再多打一发


def test_polls_until_status_enters_set():
    client = StubClient(["pending", "transcribing", "transcribing", "draft_ready"])
    detail, reached = poll_consultation_status(
        client, "c1", statuses={"draft_ready", "failed"}, interval_s=0, timeout_s=1.0
    )
    assert reached is True
    assert detail["status"] == "draft_ready"
    assert client.calls == 4


def test_timeout_returns_last_detail_without_raising():
    """超时口径：返回 (最后详情, False) 而非抛错——失败语义由调用方裁决。"""
    client = StubClient(["extracting"])
    detail, reached = poll_consultation_status(
        client, "c1", statuses={"draft_ready", "failed"}, interval_s=0, timeout_s=0.05
    )
    assert reached is False
    assert detail["status"] == "extracting"


def test_timeout_respects_deadline():
    client = StubClient(["extracting"])
    started = time.monotonic()
    _, reached = poll_consultation_status(
        client, "c1", statuses={"draft_ready"}, interval_s=0.05, timeout_s=0.1
    )
    assert reached is False
    assert time.monotonic() - started < 1.0


# ---------- 轮询循环一份：守卫（评测编排器与测试助手不再内联轮询） ----------


def _backend_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_run_orchestrator_uses_shared_polling_kernel():
    source = (_backend_root() / "evals" / "run.py").read_text(encoding="utf-8")
    assert "from evals.polling import poll_consultation_status" in source
    assert "time.sleep" not in source  # 轮询睡眠只存在于共享内核
    assert "_TERMINAL_STATUSES = " not in source  # 终态判定不自带第二份（仅有 db 一处的引用）


def test_wait_for_status_defined_only_in_conftest():
    """两处测试助手的 wait_for_status 收敛为 conftest 一份（委托共享内核）。"""
    conftest = (_backend_root() / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "def wait_for_status" in conftest
    assert "poll_consultation_status" in conftest  # 委托而非再写循环
    self_name = Path(__file__).name  # 守卫不计自身（断言里的字面量）
    for path in (_backend_root() / "tests").glob("test_*.py"):
        if path.name == self_name:
            continue
        assert "def wait_for_status" not in path.read_text(encoding="utf-8"), path.name
