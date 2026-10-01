from __future__ import annotations

import shutil
from pathlib import Path

SUPPORTED_EXTENSIONS = {".mp3", ".m4a", ".wav"}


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


def save_audio(audio_dir: Path, consultation_id: str, filename: str, upload_file) -> Path:
    """校验上传音频并保存到音频目录，返回落盘路径。

    文件名只用于展示与判定扩展名；落盘文件名使用问诊 id，避免路径注入。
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

    dest = audio_dir / f"{consultation_id}{ext}"
    audio_dir.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        shutil.copyfileobj(upload_file.file, out)
    return dest
