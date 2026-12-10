import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import main, zai_extractor
from app.extraction import TranscriptSegmentWithId
from app.fake_extractor import FakeExtractor


@pytest.fixture
def startup(monkeypatch, local_metadata):
    for key in ('EXTRACTION_IMPL', 'OLLAMA_BASE_URL', 'OLLAMA_MODEL', 'ZAI_API_KEY'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv('TRANSCRIPTION_IMPL', 'fake')
    monkeypatch.setattr(zai_extractor, '_resolve_api_key', lambda: pytest.fail('credential lookup'))
    monkeypatch.setattr(zai_extractor, '_default_transport', lambda *args: pytest.fail('cloud transport'))
    client = Mock()
    monkeypatch.setitem(sys.modules, 'ollama', SimpleNamespace(Client=client))
    return client


def test_default_app_is_fake(startup, local_metadata):
    local_metadata.side_effect = AssertionError('unexpected metadata request')
    assert isinstance(main._default_app().state.service._extractor, FakeExtractor)
    startup.assert_not_called()


@pytest.mark.parametrize('impl', ['zai', 'other-cloud'])
def test_product_rejects_nonlocal_impl(startup, monkeypatch, impl):
    monkeypatch.setenv('EXTRACTION_IMPL', impl)
    with pytest.raises(RuntimeError, match='本机'):
        main._default_app()
    startup.assert_not_called()


@pytest.mark.parametrize('url', [
    'https://compute.invalid', 'http://192.0.2.1', 'http://0.0.0.0',
    'http://localhost.compute.invalid', 'http://localhost@compute.invalid',
    'ftp://127.0.0.1', 'http://[::1', 'http://localhost:99999',
])
def test_product_rejects_invalid_or_off_machine_endpoint(startup, monkeypatch, local_metadata, url):
    local_metadata.side_effect = AssertionError('unexpected metadata request')
    monkeypatch.setenv('EXTRACTION_IMPL', 'ollama')
    monkeypatch.setenv('OLLAMA_BASE_URL', url)
    with pytest.raises(RuntimeError, match='OLLAMA_BASE_URL.*本机'):
        main._default_app()
    startup.assert_not_called()


@pytest.mark.parametrize(('url', 'target'), [
    (None, 'http://127.0.0.1:11434'),
    ('http://localhost:11000', 'http://127.0.0.1:11000'),
    ('http://[::1]:11434', 'http://[::1]:11434'),
])
def test_product_uses_direct_loopback_client(startup, monkeypatch, local_metadata, url, target):
    monkeypatch.setenv('EXTRACTION_IMPL', 'ollama')
    monkeypatch.setenv('OLLAMA_MODEL', 'synthetic:8b')
    if url is not None:
        monkeypatch.setenv('OLLAMA_BASE_URL', url)
    monkeypatch.setenv('HTTP_PROXY', 'http://proxy.invalid')
    monkeypatch.setenv('OLLAMA_HOST', 'http://compute.invalid')
    extractor = main._default_app().state.service._extractor
    local_metadata.assert_called_once_with(target + '/api/show', json={'model': 'synthetic:8b'},
                                           trust_env=False, follow_redirects=False, timeout=5)
    chat = startup.return_value.chat
    chat.assert_not_called()
    chat.return_value = SimpleNamespace(message=SimpleNamespace(content='{}'))
    extractor.extract([TranscriptSegmentWithId(id=1, speaker='其他', start_ms=0, end_ms=10, text='合成输入')])
    startup.assert_called_once_with(host=target, trust_env=False, follow_redirects=False)
    assert chat.call_args.kwargs['model'] == 'synthetic:8b'


@pytest.mark.parametrize('metadata', [None, {}, {'details': {'format': 'gguf'}},
    {'remote_model': 'other'}, {'remote_host': 'https://compute.invalid'},
    {'details': {'format': 'gguf'}, 'model_info': {'general.architecture': 5}},
    {'details': {'format': 'gguf'}, 'model_info': {'general.architecture': ' '}},
    {'details': {}, 'model_info': {'general.architecture': 'synthetic'}}, [],
])
def test_unverified_model_is_rejected(startup, local_metadata, monkeypatch, metadata):
    import httpx

    monkeypatch.setenv('EXTRACTION_IMPL', 'ollama')
    monkeypatch.setenv('OLLAMA_MODEL', 'ordinary-alias')
    if metadata is None:
        local_metadata.side_effect = httpx.ConnectError('offline')
    else:
        if 'remote_model' in metadata or 'remote_host' in metadata:
            metadata = {**local_metadata.return_value.json(), **metadata}
        local_metadata.return_value = httpx.Response(200, request=httpx.Request('POST', 'http://localhost'), json=metadata)
    with pytest.raises(RuntimeError, match='本机'):
        main._default_app()
    startup.assert_not_called()


@pytest.mark.parametrize('model', ['synthetic:cloud', 'synthetic:8b-cloud'])
def test_product_rejects_explicit_cloud_model(startup, monkeypatch, model):
    monkeypatch.setenv('EXTRACTION_IMPL', 'ollama')
    monkeypatch.setenv('OLLAMA_MODEL', model)
    with pytest.raises(RuntimeError, match='OLLAMA_MODEL.*本机'):
        main._default_app()
    startup.assert_not_called()
