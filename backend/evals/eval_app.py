"""评测 app 装配：产品 create_app + 剧本转写器 + 「保留原始文件名」命名策略。

产品上传路径的音频命名策略可注入（app.audio.AudioNamer，默认
<问诊id>.<ext>，产品行为不变）。评测注入 keep_original_namer，音频按
原始文件名落盘，剧本转写器才能按文件名 stem 查剧本；扩展名/魔数校验、
落库、后台转写提交全部走产品实现，评测不替换产品方法、不触私有件。

注意：同名音频重复上传会互相覆盖落盘文件（评测流程每个样本只上传一次，
不受影响）。
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.config import AppConfig
from app.extraction import Extractor
from app.fake_extractor import FakeExtractor
from app.app_factory import create_app
from evals.scripted_transcriber import ScriptedTranscriber


def keep_original_namer(consultation_id: str, display_name: str, ext: str) -> str:
    """评测命名策略（AudioNamer adapter）：音频按原始文件名落盘。

    问诊 id 与校验后的扩展名不参与命名；展示名进入命名策略前已被产品
    上传路径归一为 basename，此处再取一次 Path.name 兜底防路径注入。
    """
    return Path(display_name).name


def create_eval_app(
    config: AppConfig, scripts_dir: Path, extractor: Extractor | None = None
) -> FastAPI:
    """创建评测用 app：剧本转写器 + （默认）假抽取器 + 保留原始文件名命名。

    extractor 可注入后续票的 Ollama 抽取器；本票用 FakeExtractor 走通
    上传→转写→初稿全链路即可。
    """
    transcriber = ScriptedTranscriber(scripts_dir)
    return create_app(
        config, transcriber, extractor or FakeExtractor(), audio_namer=keep_original_namer
    )
