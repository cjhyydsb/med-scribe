from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

SUPPORTED_EXTENSIONS = {".mp3", ".m4a", ".wav"}

#: 音频命名策略：(问诊 id, 展示文件名, 校验后的扩展名) → 落盘文件名。
#: 默认 consultation_id_namer（<问诊id>.<ext>，产品行为）；评测注入
#: 「保留原始文件名」策略（evals.eval_app.keep_original_namer）使剧本
#: 转写器可按文件名 stem 查剧本。
AudioNamer = Callable[[str, str, str], str]


def consultation_id_namer(consultation_id: str, display_name: str, ext: str) -> str:
    """默认命名策略：落盘为 <问诊id>.<ext>——展示名不参与落盘，避免路径注入。"""
    return f"{consultation_id}{ext}"


class AudioValidationError(Exception):
    """音频文件不合法（格式不支持或已损坏），message 为面向用户的中文提示。"""


def _check_magic(ext: str, header: bytes) -> bool:
    if ext == ".wav":
        return header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    if ext == ".mp3":
        if header[:3] == b"ID3":
            return True
        return len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0
    if ext == ".m4a":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    return False


def save_audio(
    audio_dir: Path,
    consultation_id: str,
    filename: str,
    upload_file,
    namer: AudioNamer = consultation_id_namer,
) -> Path:
    """校验上传音频并保存到音频目录，返回落盘路径。

    文件名只用于展示与判定扩展名；落盘文件名由命名策略给出（默认
    <问诊id>.<ext>，防路径注入）。命名策略不影响扩展名与魔数校验。
    """
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise AudioValidationError(
            f"不支持的音频格式（{ext or '无扩展名'}），仅支持 mp3、m4a、wav"
        )

    header = upload_file.file.read(16)
    upload_file.file.seek(0)
    if not _check_magic(ext, header) or not header:
        raise AudioValidationError("音频文件已损坏或无法识别，请检查后重新上传")

    dest = audio_dir / namer(consultation_id, filename, ext)
    audio_dir.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        shutil.copyfileobj(upload_file.file, out)
    return dest
