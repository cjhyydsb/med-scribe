"""FunASR 真实转写实现：SenseVoiceSmall + FSMN-VAD + CAM++ 说话人分离。

按 docs/integration.md「替换为 FunASR 真实现的步骤清单」接入，经既有
Transcriber 端口注入。模型走本机 ModelScope 缓存（~/.cache/modelscope），
缺失时由 modelscope 自动下载。

- 音频预处理：mp3/m4a 等非 wav 先经系统 ffmpeg 转 16k 单声道 wav；
- 识别：SenseVoiceSmall（中文效果好、CPU 实时率高），rich 标记后处理清理；
- 分段：VAD 切句 + 句级时间戳（sentence_info 的 start/end，毫秒）；
- 说话人：CAM++ 声纹聚类给出句级 spk 局部编号，再按业务规则映射为
  医生/患者（问句占比高者为医生，平局时首句说话人为医生——医生开场问诊）；
  聚类编号超过两个时，占比最大的两个参与映射，其余归「其他」。
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from concurrent.futures import Future
from pathlib import Path
from threading import Lock

from app.transcription import TranscriptSegment

logger = logging.getLogger(__name__)

_MODEL_ID = "iic/SenseVoiceSmall"
_VAD_MODEL = "fsmn-vad"
_SPK_MODEL = "cam++"
_PUNC_MODEL = "ct-punc"

_QUESTION_RE = re.compile(r"[?？]$")
_QUESTION_HINT_RE = re.compile(r"(吗[?？]?|呢[?？]?|有没有|是不是|要不要|多久|几[天次个]|什么情况)")

#: SenseVoice 情感标记经后处理会落成 emoji（如 <|HAPPY|> → 😊），转写文本中剔除。
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF\u2B50\u2705\u274C]+"
)


def _ensure_wav_16k_mono(audio_path: Path) -> Path:
    """非 wav 输入先转 16k 单声道 wav（docs/integration.md 稳妥做法）。"""
    if audio_path.suffix.lower() == ".wav":
        return audio_path
    target = Path(tempfile.mkstemp(suffix=".wav")[1])
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(audio_path),
         "-ac", "1", "-ar", "16000", str(target)],
        check=True, capture_output=True,
    )
    return target


def _map_speakers(sentence_info: list[dict]) -> list[str]:
    """CAM++ 聚类局部编号 → 医生/患者/其他。

    规则：按说话时长占比取前两个聚类；问句占比（句尾问号或疑问词）高者为
    医生，平局（含零问句）时首句说话人为医生；其余聚类归「其他」。
    """
    durations: dict[int, float] = {}
    questions: dict[int, int] = {}
    utterances: dict[int, int] = {}
    for sent in sentence_info:
        spk = sent.get("spk")
        text = (sent.get("text") or "").strip()
        if spk is None or not text:
            continue
        dur = max(0, int(sent.get("end", 0)) - int(sent.get("start", 0)))
        durations[spk] = durations.get(spk, 0) + dur
        questions[spk] = questions.get(spk, 0) + (1 if _is_question(text) else 0)
        utterances[spk] = utterances.get(spk, 0) + 1
    if not durations:
        return ["其他"] * len(sentence_info)
    top = sorted(durations, key=lambda s: durations[s], reverse=True)[:2]
    if len(top) == 1:
        return ["其他" if sent.get("spk") != top[0] else "其他" for sent in sentence_info]
    first_spk = next((s.get("spk") for s in sentence_info if s.get("spk") is not None), None)
    a, b = top
    a_ratio = questions.get(a, 0) / max(1, utterances.get(a, 1))
    b_ratio = questions.get(b, 0) / max(1, utterances.get(b, 1))
    if a_ratio == b_ratio:
        doctor = first_spk if first_spk in top else a
    else:
        doctor = a if a_ratio > b_ratio else b
    patient = b if doctor == a else a
    return [
        "医生" if sent.get("spk") == doctor else "患者" if sent.get("spk") == patient else "其他"
        for sent in sentence_info
    ]


def _is_question(text: str) -> bool:
    return bool(_QUESTION_RE.search(text) or _QUESTION_HINT_RE.search(text))


class FunASRTranscriber:
    """真实 Transcriber：FunASR（SenseVoice）转写，模型懒加载、进程内复用。"""

    def __init__(self, device: str = "cpu") -> None:
        self._device = device
        self._load_lock = Lock()
        self._load: Future | None = None

    def warmup(self) -> None:
        """预加载模型（启动期后台线程调用，避免首次上传干等模型加载）。"""
        self._load_model()

    def _load_model(self):
        with self._load_lock:
            load = self._load
            loader = load is None
            if loader:
                self._load = load = Future()

        if not loader:
            return load.result()

        try:
            from funasr import AutoModel
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            logger.info("加载 FunASR 模型：%s（首次加载较慢）", _MODEL_ID)
            # punc_model 不可省：spk 说话人分离依赖标点切句，缺失时 funasr 会
            # 退化到 vad_segment 模式（多句粘连、说话人归属失真，实测告警）
            model = AutoModel(
                model=_MODEL_ID,
                vad_model=_VAD_MODEL,
                vad_kwargs={"max_single_segment_time": 30000},
                punc_model=_PUNC_MODEL,
                spk_model=_SPK_MODEL,
                disable_update=True,
                device=self._device,
            )
        except BaseException as error:
            with self._load_lock:
                load.set_exception(error)
                self._load = None
            raise
        loaded = model, rich_transcription_postprocess
        load.set_result(loaded)
        return loaded

    def transcribe(self, audio_path: Path) -> list[TranscriptSegment]:
        model, postprocess = self._load_model()
        wav_path = _ensure_wav_16k_mono(Path(audio_path))
        try:
            res = model.generate(
                input=str(wav_path),
                sentence_timestamp=True,
                cache={},
                batch_size_s=60,
                merge_vad=False,
            )
        finally:
            if wav_path != audio_path:
                wav_path.unlink(missing_ok=True)
        sentence_info = (res[0] or {}).get("sentence_info") or []
        speakers = _map_speakers(sentence_info)
        segments: list[TranscriptSegment] = []
        for sent, speaker in zip(sentence_info, speakers):
            text = _EMOJI_RE.sub("", postprocess(sent.get("text") or "")).strip()
            if not text:
                continue
            segments.append(TranscriptSegment(
                speaker=speaker,
                start_ms=int(sent.get("start", 0)),
                end_ms=int(sent.get("end", 0)),
                text=text,
            ))
        return segments
