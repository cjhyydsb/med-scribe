"""评测 app 装配：产品 create_app + 剧本转写器 + 上传音频保留原始文件名。

为什么需要本模块：产品 ConsultationService.create_from_upload 把上传音频
改名为 <问诊id>.<ext>（防路径注入，见 app/audio.py），而剧本转写器按
音频文件名 stem 查剧本。本工厂仅在评测进程内对评测持有的 service 实例
替换 create_from_upload——校验/落库/异步调度仍复用产品实现（含魔数
校验），产品代码零改动。

注意：同名音频重复上传会互相覆盖落盘文件（评测流程每个样本只上传一次，
不受影响）。
"""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile

from app.audio import save_audio
from app.config import AppConfig
from app.fake_extractor import FakeExtractor
from app.main import create_app
from app.extraction import Extractor
from evals.scripted_transcriber import ScriptedTranscriber


def create_eval_app(
    config: AppConfig, scripts_dir: Path, extractor: Extractor | None = None
) -> FastAPI:
    """创建评测用 app：剧本转写器 + （默认）假抽取器。

    extractor 可注入后续票的 Ollama 抽取器；本票用 FakeExtractor 走通
    上传→转写→初稿全链路即可。
    """
    transcriber = ScriptedTranscriber(scripts_dir)
    app = create_app(config, transcriber, extractor or FakeExtractor())
    _keep_audio_filenames(app)
    return app


def _keep_audio_filenames(app: FastAPI) -> None:
    """替换本 app service 实例的上传建档：音频按原始文件名落盘。

    实现与 app.service.ConsultationService.create_from_upload 保持同形，
    仅落盘文件名不同；若产品实现变更，此处需同步（端到端测试会兜住漂移）。
    """
    service = app.state.service
    config: AppConfig = app.state.config

    def create_from_upload(file: UploadFile) -> dict:
        display_name = file.filename.replace("\\", "/").split("/")[-1]
        consultation_id = uuid.uuid4().hex
        # 先走产品 save_audio（扩展名 + 魔数校验，落盘为 <问诊id>.<ext>），
        # 再改回原始文件名，使剧本转写器可按 stem 查剧本。
        dest = save_audio(config.audio_dir, consultation_id, display_name, file)
        final = config.audio_dir / Path(display_name).name
        if final != dest:
            dest.replace(final)
        record = app.state.db.insert_consultation(
            consultation_id=consultation_id,
            audio_file_name=display_name,
            audio_path=final,
        )
        service._executor.submit(service._run_transcription, consultation_id, final)
        return record

    service.create_from_upload = create_from_upload  # type: ignore[method-assign]
