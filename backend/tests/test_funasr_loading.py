import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event, Thread
from types import ModuleType

import pytest

from app.funasr_transcriber import FunASRTranscriber


@pytest.mark.parametrize('failure', ['conversion', 'inference', None])
def test_converted_audio_lifetime(tmp_path, monkeypatch, failure):
    from unittest.mock import Mock

    source = tmp_path / 'sample.mp3'
    source.write_bytes(b'synthetic')
    converted = []

    def convert(args, **kwargs):
        path = Path(args[-1])
        converted.append(path)
        path.write_bytes(b'synthetic wav')
        if failure == 'conversion':
            raise RuntimeError(failure)

    def generate(input, **kwargs):
        assert Path(input).read_bytes() == b'synthetic wav'
        if failure == 'inference':
            raise RuntimeError(failure)
        return [{}]

    monkeypatch.setattr('app.funasr_transcriber.subprocess.run', convert)
    monkeypatch.setattr('tempfile.tempdir', str(tmp_path))
    monkeypatch.setitem(sys.modules, 'funasr', Mock(AutoModel=Mock(return_value=Mock(generate=generate))))
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            FunASRTranscriber().transcribe(source)
    else:
        assert FunASRTranscriber().transcribe(source) == []
    assert converted and not converted[0].exists()
    assert source.read_bytes() == b'synthetic'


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
            builds.append(options)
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
    monkeypatch.setitem(sys.modules, "funasr", funasr)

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
    assert builds[0]['model'] == 'paraformer-zh'
    if fail:
        fail = False
        assert [segment.text for segment in transcriber.transcribe(Path("retry.wav"))] == ["retry"]
        assert len(builds) == 2
