import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Thread
from types import ModuleType

import pytest

from app.funasr_transcriber import FunASRTranscriber


def start(call, *args):
    outcome = Future()

    def run():
        try:
            outcome.set_result(call(*args))
        except BaseException as error:
            outcome.set_exception(error)

    Thread(target=run, daemon=True).start()
    return outcome


@pytest.mark.parametrize("warmup", [True, False], ids=["warmup", "two-transcripts"])
@pytest.mark.parametrize("fail", [False, True], ids=["success", "failed-load"])
def test_overlapping_loads(monkeypatch, warmup, fail):
    loading = Event()
    joined = Event()
    release = Event()
    builds = []

    class Model:
        def __init__(self, **options):
            builds.append(self)
            if len(builds) > 1:
                joined.set()
            loading.set()
            assert release.wait(5)
            if fail:
                raise RuntimeError("synthetic load failure")

        def generate(self, *, input, **options):
            return [{"sentence_info": [{"text": Path(input).stem}]}]

    funasr = ModuleType("funasr")
    funasr.AutoModel = Model
    utils = ModuleType("funasr.utils.postprocess_utils")
    utils.rich_transcription_postprocess = str.strip
    monkeypatch.setitem(sys.modules, "funasr", funasr)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)

    class ObservedLoad(Future):
        def result(self, timeout=None):
            if not self.done():
                joined.set()
            return super().result(timeout)

    monkeypatch.setattr("app.funasr_transcriber.Future", ObservedLoad, raising=False)
    transcriber = FunASRTranscriber()
    first = start(transcriber.warmup) if warmup else start(transcriber.transcribe, Path("first.wav"))
    try:
        assert loading.wait(5)
        second = start(transcriber.transcribe, Path("second.wav"))
        assert joined.wait(5)
    finally:
        release.set()

    if fail:
        for caller in (first, second):
            with pytest.raises(RuntimeError, match="synthetic load failure"):
                caller.result(timeout=5)
    else:
        first_result = first.result(timeout=5)
        if warmup:
            assert first_result is None
        else:
            assert [segment.text for segment in first_result] == ["first"]
        assert [segment.text for segment in second.result(timeout=5)] == ["second"]
    assert len(builds) == 1
    if fail:
        fail = False
        assert [segment.text for segment in transcriber.transcribe(Path("retry.wav"))] == ["retry"]
        assert len(builds) == 2
