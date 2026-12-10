"""智谱 GLM（OpenAI 兼容端点）真实抽取实现：经既有 Extractor 端口注入。

与 OllamaExtractor 的关系：同一抽取契约的另一条传输层——system/user prompt
构建、锚点校验、出口自校验全部继承复用（唯一源），本模块只负责 OpenAI 兼容
chat/completions 的请求形状与响应解析。

服务地址与模型（用户「zcode 的 glm5.3 flash」——ZCode/pi coding plan 同一账号体系）：
- base_url 默认 https://open.bigmodel.cn/api/coding/paas/v4（智谱 coding plan 端点）
- 模型默认 glm-5.3-flash；API key 解析链：构造参数 → 环境变量 ZAI_API_KEY →
  `pi auth print-api-key --provider zai-coding-cn`（本机 ZCode 凭证，延迟解析并缓存）
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
from typing import Any, Callable

from app.ollama_extractor import OllamaExtractor, _build_system_prompt, _build_user_prompt

logger = logging.getLogger(__name__)

#: 智谱 coding plan OpenAI 兼容端点（app.extractor_factory.ZAI_DEFAULT_BASE_URL 同源值）。
DEFAULT_ZAI_BASE_URL = "https://open.bigmodel.cn/api/coding/paas/v4"

#: 传输层类型：(path, headers, payload) -> 响应 JSON 字典。
HttpCallable = Callable[..., dict]


class ZaiExtractionError(ValueError):
    """GLM 抽取失败：HTTP 层或模型输出无法解析为契约初稿。"""


def _default_transport(base_url: str, timeout: float) -> HttpCallable:
    """默认传输层：httpx 直连 OpenAI 兼容端点。延迟导入，fake 档无需网络。"""
    import httpx

    client = httpx.Client(base_url=base_url, timeout=timeout)

    def _post(path: str, headers: dict, payload: dict) -> dict:
        response = client.post(path, headers=headers, json=payload)
        if response.status_code != 200:
            raise ZaiExtractionError(
                f"GLM 接口返回 HTTP {response.status_code}：{response.text[:300]}"
            )
        return response.json()

    return _post


def _resolve_api_key() -> str:
    """API key 解析链：环境变量 ZAI_API_KEY → 本机 pi（ZCode）coding plan 凭证。"""
    env_key = os.environ.get("ZAI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        result = subprocess.run(
            ["pi", "auth", "print-api-key", "--provider", "zai-coding-cn"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        key = result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise ZaiExtractionError(
            "未提供 GLM API key：请设置环境变量 ZAI_API_KEY，"
            f"或确保本机 pi 凭证可用（pi auth print-api-key）：{exc}"
        ) from exc
    if not key:
        raise ZaiExtractionError("pi auth print-api-key 未返回 API key")
    return key


class ZaiExtractor(OllamaExtractor):
    """真实 Extractor：智谱 GLM（OpenAI 兼容）抽取病历初稿。

    继承 OllamaExtractor 的锚点校验（_build_draft）与计数器语义
    （dropped_anchor_field_count / removed_anchor_id_count 供评测报告读取）。
    """

    def __init__(
        self,
        model: str = "glm-5.3-flash",
        base_url: str = DEFAULT_ZAI_BASE_URL,
        api_key: str | None = None,
        transport: HttpCallable | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(model=model, base_url=base_url, transport=None)
        self._api_key = api_key
        self._http_transport = transport
        self._timeout = timeout

    def extract(self, segments):  # type: ignore[override]
        from app.extraction import Draft, TranscriptSegmentWithId

        if not segments:
            return Draft.empty()

        transport = self._http_transport or _default_transport(self._base_url, self._timeout)
        self._http_transport = transport
        key = self._api_key or _resolve_api_key()
        self._api_key = key
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _build_system_prompt()},
                {"role": "user", "content": _build_user_prompt(segments)},
            ],
            "temperature": 0,
            # 契约 schema 已全文写入 system prompt；json_object 保证输出可解析
            "response_format": {"type": "json_object"},
            # 抽取任务确定性优先，关闭思考链（思考文本不进 content，避免 token 浪费）
            "thinking": {"type": "disabled"},
        }
        data = transport(
            "/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            payload=payload,
        )
        return self._build_draft(self._parse_content(data), {seg.id for seg in segments})

    @staticmethod
    def _parse_content(data: dict) -> dict:
        choices = data.get("choices") or []
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ZaiExtractionError(f"模型未返回文本内容：{data!r:.300}")
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning("模型输出不是合法 JSON：%r", content[:200])
            raise ZaiExtractionError(f"初稿模型输出不是合法 JSON：{exc}") from exc
        if not isinstance(parsed, dict):
            raise ZaiExtractionError(
                f"初稿模型输出不是 JSON 对象：{type(parsed).__name__}"
            )
        return parsed
