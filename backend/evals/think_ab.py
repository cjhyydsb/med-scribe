"""think A/B 验证载具(#19):单一 think 维度变换下重跑失控样本。

背景(bench-run-2026-10-02.md §七.1、§十.2):qwen3:8b 对 imcs21-dev-0010 在
组合 A(请求不带 think 键)下思考失控,temperature 0 在同一 serve 进程内复现
两次,重启 ollama serve 才清除。本载具在 OllamaExtractor 的真实请求形态(同
system prompt / 同契约 format / 同 options)之上,仅变换单一 think 维度,逐臂执行:

- control      组合 A 对照:请求原样(不带 think 键)——验证失控是否复现
- think_false  请求加 think=False——验证失控是否消失 + format 是否仍被遵守
               (think+format 组合 bug 见 docs/research/ollama-structured-output.md §4)
- no_think_soft system prompt 末尾追加 /no_think(Qwen3 chat template 软开关,
               不走 think 参数路径)

用法(backend/ 目录;先起 SSH 隧道 evals.tunnel):

    .venv/bin/python -m evals.think_ab --arm control       --model qwen3:8b
    .venv/bin/python -m evals.think_ab --arm think_false   --model qwen3:8b
    .venv/bin/python -m evals.think_ab --arm no_think_soft --model qwen3:8b

一次进程跑一个臂(单臂单产物,timeout 判定互不污染)。产物落 gitignored 的
data/think-ab/<run_id>/<arm>.json:结局(ok/timeout/error)、耗时、响应统计
(thinking 字数/计数字段)、draft 全文与摘要、实际发出的请求参数留档。
**产物含数据集衍生的转写与模型输出,不入仓库/文档**(ADR-0009 数据边界;
研究记录只引样本 ID 与统计量,见 docs/research/think-ab-2026-10-02.md)。

失控臂的现场处置(臂间手工执行,载具不做):客户端超时后服务端仍在生成,
`ollama stop <model>` 上次无效,需在服务器上 kill ollama serve 后以
/root/start-ollama.sh 重新拉起,再跑下一臂。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from app.extraction import TranscriptSegmentWithId
from app.extractor_factory import DEFAULT_BASE_URL
from evals.output import dump_json, sanitize_tag

#: 三条臂位:think 维度的全部候选处置(对照 / API 硬开关 / prompt 软开关)。
ARMS = ("control", "think_false", "no_think_soft")

#: 软开关文本:追加到 system prompt 末尾(Qwen3 chat template 约定)。
NO_THINK_SUFFIX = "\n/no_think"

#: 默认模型:#19 失控样本所在的 8B 档(evals.run 的 DEFAULT_MODEL 是 35B 开发档,
#: 此处错用会静默跑错模型档,故显式钉住;OLLAMA_MODEL 环境变量可覆盖)。
DEFAULT_ARM_MODEL = "qwen3:8b"

#: 失控样本(#19 票面):8B 组合 A 下思考失控两次的输入。
DEFAULT_SCRIPT = Path(__file__).resolve().parent / "data" / "scripts" / "imcs21-dev-0010.json"


class ArmTransport:
    """臂位包装传输层:按臂位改动单一维度,其余参数逐字透传。

    变更在副本上进行,不污染调用方传入的 kwargs;last_response /
    last_kwargs 留档实际请求与原始响应,供证据采集。
    """

    def __init__(self, arm: str, inner: Any):
        if arm not in ARMS:
            raise ValueError(f"未知臂位 {arm!r},可选:{'/'.join(ARMS)}")
        self.arm = arm
        self.inner = inner
        self.last_response: Any = None
        self.last_kwargs: dict[str, Any] | None = None

    def __call__(self, **kwargs: Any) -> Any:
        sent = dict(kwargs)
        if self.arm == "think_false":
            sent["think"] = False
        elif self.arm == "no_think_soft":
            messages = [dict(message) for message in sent["messages"]]
            messages[0]["content"] = str(messages[0]["content"]) + NO_THINK_SUFFIX
            sent["messages"] = messages
        self.last_kwargs = sent
        response = self.inner(**sent)
        self.last_response = response
        return response


def _is_timeout(exc: BaseException) -> bool:
    """按异常类谱系判定超时(httpx.ReadTimeout/ConnectTimeout 等,名称含 Timeout)。"""
    return any("timeout" in cls.__name__.lower() for cls in type(exc).__mro__)


def response_stats(response: Any) -> dict[str, Any]:
    """防御式提取响应统计:content/thinking 字数与采样计数字段,缺省为 None。"""
    message = getattr(response, "message", None)
    content = getattr(message, "content", None)
    thinking = getattr(message, "thinking", None)
    stats: dict[str, Any] = {
        "content_chars": len(content) if isinstance(content, str) else None,
        "thinking_chars": len(thinking) if isinstance(thinking, str) else None,
        "thinking_present": thinking is not None,
    }
    for key in ("prompt_eval_count", "prompt_eval_duration", "eval_count", "eval_duration", "total_duration"):
        value = getattr(response, key, None)
        stats[key] = value if isinstance(value, (int, float)) else None
    return stats


def _real_transport(base_url: str, timeout_s: float) -> Any:
    """真件内层传输:ollama 库 Client,httpx 超时即本臂的失控判定线。"""
    from ollama import Client

    return Client(host=base_url, timeout=timeout_s).chat


def run_arm(
    *,
    arm: str,
    segments: list[TranscriptSegmentWithId],
    model: str,
    base_url: str | None = None,
    transport: Any = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """单臂执行:OllamaExtractor 真实请求形态 + 臂位包装,任何结局不抛异常。

    transport 缺省时按 base_url/timeout_s 构造真件传输;测试注入 mock。
    返回产物 dict(见模块 docstring),结局 outcome ∈ ok / timeout / error:
    - ok:抽取成功,draft_payload/draft_summary/response_stats 齐全;
    - timeout:客户端超时(失控形态),服务端可能仍在生成,见模块 docstring 处置;
    - error:其余异常(含 content 非合法 JSON——think+format 组合 bug 的形态)。
    """
    from app.ollama_extractor import OllamaExtractor

    base_url = base_url or DEFAULT_BASE_URL
    inner = transport or _real_transport(base_url, timeout_s)
    arm_transport = ArmTransport(arm, inner)
    extractor = OllamaExtractor(model=model, base_url=base_url, transport=arm_transport)

    started = time.perf_counter()
    product: dict[str, Any] = {
        "arm": arm,
        "model": model,
        "base_url": base_url,
        "timeout_s": timeout_s,
        "segment_count": len(segments),
        "outcome": None,
        "error": None,
        "extract_ms": None,
        "response_stats": None,
        "draft_payload": None,
        "draft_summary": None,
    }
    draft = None
    exc: Exception | None = None
    try:
        draft = extractor.extract(segments)
    except Exception as caught:  # noqa: BLE001 —— 单臂执行器:任何结局落产物,不中断验证
        exc = caught

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    product["extract_ms"] = elapsed_ms
    if exc is None:
        product["outcome"] = "ok"
    else:
        # 失控除 ReadTimeout 外也可能以连接重置等非 Timeout 异常形态浮出:
        # 耗时贴近客户端上限(≥95%)即按 timeout 判,不冤枉成 error
        product["outcome"] = (
            "timeout" if _is_timeout(exc) or elapsed_ms >= timeout_s * 1000 * 0.95 else "error"
        )
        product["error"] = f"{type(exc).__name__}: {exc}"
    product["request"] = {"arm": arm, "kwargs": arm_transport.last_kwargs}
    if exc is not None:
        if arm_transport.last_response is not None:
            product["response_stats"] = response_stats(arm_transport.last_response)
        return product

    product["response_stats"] = response_stats(arm_transport.last_response)
    payload = draft.to_payload()
    product["draft_payload"] = payload
    product["draft_summary"] = {
        "nonempty": sum(1 for value in payload.values() if value is not None),
        "null": sum(1 for value in payload.values() if value is None),
    }
    return product


def load_script_segments(script_path: Path) -> tuple[str, list[TranscriptSegmentWithId]]:
    """读剧本 JSON → (sample_id, 分段列表);id 按顺序 1..N(与产品分段 ID 口径一致)。"""
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    sample_id = script.get("id") or Path(script_path).stem
    segments = [
        TranscriptSegmentWithId(
            id=index,
            speaker=seg["speaker"],
            start_ms=0,  # 剧本无时间戳;抽取请求只用 id/speaker/text
            end_ms=0,
            text=seg["text"],
        )
        for index, seg in enumerate(script["segments"], start=1)
    ]
    return sample_id, segments


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="evals.think_ab",
        description="think A/B 验证:OllamaExtractor 真实请求形态 + 单一 think 维度变换(#19)",
    )
    parser.add_argument("--arm", required=True, choices=list(ARMS), help="臂位")
    parser.add_argument(
        "--model", default=os.environ.get("OLLAMA_MODEL", DEFAULT_ARM_MODEL),
        help=f"ollama 模型名(默认 {DEFAULT_ARM_MODEL},#19 失控样本所在档;OLLAMA_MODEL 可覆盖)",
    )
    parser.add_argument(
        "--base-url", default=os.environ.get("OLLAMA_BASE_URL", DEFAULT_BASE_URL)
    )
    parser.add_argument(
        "--script", type=Path, default=DEFAULT_SCRIPT,
        help="剧本 JSON(默认 imcs21-dev-0010,#19 失控样本)",
    )
    parser.add_argument(
        "--timeout", type=float, default=300.0,
        help="客户端超时秒数,即失控判定线(默认 300)",
    )
    parser.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "data" / "think-ab",
        help="产物根目录(默认 evals/data/think-ab,gitignored)",
    )
    args = parser.parse_args(argv)

    sample_id, segments = load_script_segments(args.script)
    run_dir = args.out / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{sanitize_tag(args.model)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    product = run_arm(
        arm=args.arm,
        segments=segments,
        model=args.model,
        base_url=args.base_url,
        timeout_s=args.timeout,
    )
    product["sample_id"] = sample_id
    product["script"] = str(args.script)
    out_path = run_dir / f"{args.arm}.json"
    dump_json(out_path, product)

    stats = product["response_stats"] or {}
    print(
        f"臂 {args.arm}({sample_id},{args.model}):{product['outcome']},"
        f"耗时 {product['extract_ms']}ms,thinking {stats.get('thinking_chars')} 字,"
        f"draft 非空 {product['draft_summary'] and product['draft_summary']['nonempty']}/8"
        + (f",错误:{product['error']}" if product["error"] else "")
    )
    print(f"产物:{out_path}")


if __name__ == "__main__":
    main()
