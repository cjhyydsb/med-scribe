"""抽取实现工厂测试：产品入口（app.main）与评测 harness（evals.run）共用同一分派与默认值。

被测缝：
- app.extractor_factory —— fake/ollama 分派与默认 base_url/模型名的唯一源（ADR-0006 开发档）
- app.main._default_extractor / evals.run —— 消费同一工厂，不各自维护默认值
"""

from __future__ import annotations

import pytest


def test_factory_dispatches_fake_and_ollama_with_shared_defaults():
    from app.extractor_factory import DEFAULT_BASE_URL, DEFAULT_MODEL, build_extractor
    from app.fake_extractor import FakeExtractor
    from app.ollama_extractor import OllamaExtractor

    assert DEFAULT_BASE_URL == "http://127.0.0.1:11434"
    assert DEFAULT_MODEL == "qwen3.6:35b-a3b"  # ADR-0006 开发档

    assert isinstance(build_extractor("fake"), FakeExtractor)

    ollama = build_extractor("ollama")
    assert isinstance(ollama, OllamaExtractor)
    assert ollama._model == DEFAULT_MODEL
    assert ollama._base_url == DEFAULT_BASE_URL

    explicit = build_extractor("ollama", base_url="http://ollama.test:11434", model="qwen3:8b")
    assert explicit._model == "qwen3:8b"
    assert explicit._base_url == "http://ollama.test:11434"

    with pytest.raises(ValueError, match="fake / ollama"):
        build_extractor("gpt-9999")


def test_benchmark_entry_does_not_load_product(monkeypatch, tmp_path):
    import subprocess
    import sys

    monkeypatch.setenv('EXTRACTION_IMPL', 'ollama')
    monkeypatch.setenv('OLLAMA_BASE_URL', 'http://compute.invalid')
    monkeypatch.setenv('TRANSCRIPTION_IMPL', 'funasr')
    from test_eval_run import write_script

    write_script(tmp_path / 'scripts', 'sample')
    subprocess.run([sys.executable, '-c', "import sys; sys.modules['funasr'] = None; import evals.run; "
                    "assert 'app.main' not in sys.modules; evals.run.main(sys.argv[1:])",
                    '--impl', 'fake', '--scripts-dir', str(tmp_path / 'scripts'), '--gold-dir', str(tmp_path / 'gold'),
                    '--out', str(tmp_path), '--run-id', 'synthetic'], check=True)
    assert (tmp_path / 'synthetic' / 'sample.json').is_file()


def test_run_and_main_consume_the_same_factory(monkeypatch, local_metadata):
    """evals.run 与 app.main 不各自维护分派/默认值：evals.run 直接再出工厂函数，
    app.main 的 ollama 档缺省与工厂常量同源。"""
    import app.main
    import evals.run
    from app import extractor_factory
    from app.ollama_extractor import OllamaExtractor

    assert evals.run.build_extractor is extractor_factory.build_extractor

    monkeypatch.setenv("EXTRACTION_IMPL", "ollama")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    extractor = app.main._default_extractor()
    assert isinstance(extractor, OllamaExtractor)
    assert extractor._model == extractor_factory.DEFAULT_MODEL
    assert extractor._base_url == extractor_factory.DEFAULT_BASE_URL


def test_ollama_extractor_constructor_default_shares_factory_constant():
    """OllamaExtractor 构造默认 base_url 同样指向工厂常量（不第三处手写）。"""
    from app import extractor_factory
    from app.ollama_extractor import OllamaExtractor

    extractor = OllamaExtractor(model="qwen3:8b", transport=lambda **kwargs: None)
    assert extractor._base_url == extractor_factory.DEFAULT_BASE_URL
