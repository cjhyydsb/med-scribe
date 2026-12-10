from ipaddress import ip_address
from urllib.parse import urlsplit

from app.extraction import Extractor
from app.extractor_factory import DEFAULT_BASE_URL, DEFAULT_MODEL, build_extractor
from app.ollama_extractor import ChatCallable


def _loopback_url(value: str) -> str:
    try:
        url = urlsplit(value)
        host = url.hostname
        if (
            url.scheme not in ('http', 'https') or not host or '%' in host
            or url.username is not None or url.path not in ('', '/')
            or url.query or url.fragment
        ):
            raise ValueError
        address = ip_address('127.0.0.1' if host == 'localhost' else host)
        if not address.is_loopback or url.port == 0:
            raise ValueError
        literal = f'[{address}]' if address.version == 6 else str(address)
        port = f':{url.port}' if url.port is not None else ''
        return f'{url.scheme}://{literal}{port}'
    except ValueError:
        raise RuntimeError('OLLAMA_BASE_URL 仅允许本机回环 HTTP(S) 服务地址') from None


def _direct_chat(url: str) -> ChatCallable:
    from ollama import Client

    return Client(host=url, trust_env=False, follow_redirects=False).chat


def build_product_extractor(impl: str, base_url: str | None, model: str | None) -> Extractor:
    if impl == 'fake':
        return build_extractor(impl)
    if impl != 'ollama':
        raise RuntimeError(f'EXTRACTION_IMPL={impl!r} 不允许：产品只支持 fake 或本机 Ollama')
    model = (model or DEFAULT_MODEL).strip()
    if model.lower().endswith((':cloud', '-cloud')):
        raise RuntimeError('OLLAMA_MODEL 不允许云端模型，请选择本机模型')
    return build_extractor(
        impl, base_url=_loopback_url(base_url or DEFAULT_BASE_URL), model=model,
        ollama_transport_factory=_direct_chat,
    )
