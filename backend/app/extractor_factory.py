"""抽取实现工厂：fake/ollama 分派与默认 base_url/模型名的唯一源。

产品入口（app.main._default_extractor，环境变量 EXTRACTION_IMPL 选择）与评测
harness（evals.run，--impl 选择）共用本工厂，不得各自维护分派或默认值
（code review F5：默认值双写）。默认值口径见 docs/integration.md 与 ADR-0006。
"""

from __future__ import annotations

from app.extraction import Extractor
from app.fake_extractor import FakeExtractor

#: ollama 档默认服务地址。
DEFAULT_BASE_URL = "http://127.0.0.1:11434"

#: ollama 档默认模型名（ADR-0006 开发档；部署档 Qwen3-8B 经参数/环境变量覆盖）。
DEFAULT_MODEL = "qwen3.6:35b-a3b"


def build_extractor(
    impl: str, *, base_url: str | None = None, model: str | None = None
) -> Extractor:
    """按实现名构造抽取器：fake（假件）或 ollama（真实 LLM，缺省用 DEFAULT_*）。"""
    if impl == "fake":
        return FakeExtractor()
    if impl == "ollama":
        from app.ollama_extractor import OllamaExtractor

        return OllamaExtractor(
            model=model or DEFAULT_MODEL,
            base_url=base_url or DEFAULT_BASE_URL,
        )
    raise ValueError(f"未知的抽取实现 {impl!r}，可选值：fake / ollama")
