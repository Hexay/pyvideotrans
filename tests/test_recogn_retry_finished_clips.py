"""A retry must only request the clips that are not finished yet. No network."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import openai
import pytest
from tenacity import RetryError, stop_after_attempt
from videotrans.configure.config import app_cfg
from videotrans.configure.excepts import StopTask
from videotrans.recognition import _openairecognapi, _siliconflow
from videotrans.recognition._openairecognapi import OpenaiAPIRecogn
from videotrans.recognition._siliconflow import SiliconflowASR

CLIPS = 4


class Service:
    """Answers with the clip number, or with the replies planned for a clip."""

    def __init__(self, plan=None):
        self.plan = {clip: list(replies) for clip, replies in (plan or {}).items()}
        self.requests = []

    def reply(self, filename):
        clip = int(filename.removesuffix(".wav").rsplit("_", 1)[1])
        self.requests.append(clip)
        planned = self.plan.get(clip)
        reply = planned.pop(0) if planned else {"text": f"text {clip}"}
        if isinstance(reply, Exception):
            raise reply
        return reply


def _openai(monkeypatch, service):
    client = MagicMock()
    client.audio.transcriptions.create.side_effect = lambda **kw: SimpleNamespace(
        **service.reply(kw["file"][0])
    )
    monkeypatch.setattr(_openairecognapi, "OpenAI", lambda **kw: client)
    return OpenaiAPIRecogn


def _siliconflow_api(monkeypatch, service):
    def post(url, files, **kw):
        body = service.reply(files["file"][0])
        return SimpleNamespace(json=lambda: body, text=str(body))

    monkeypatch.setattr(_siliconflow.requests, "post", post)
    return SiliconflowASR


def _server_error():
    request = httpx.Request("POST", "http://127.0.0.1:9/")
    return openai.InternalServerError(
        "server error", response=httpx.Response(500, request=request), body=None
    )


# SiliconFlow documents a bare JSON string as the body of a 504
CHANNELS = [
    pytest.param(_openai, _server_error, 5, id="openai"),
    pytest.param(_siliconflow_api, lambda: "timeout", 2, id="siliconflow"),
]
BUSY = {"message": "Model service overloaded"}


@pytest.fixture
def start(monkeypatch, tmp_path):
    def _start(channel, service):
        cls = channel(monkeypatch, service)
        waits = []
        cuts = []

        def cut_audio(self):
            cuts.append(1)
            clips = []
            for i in range(CLIPS):
                path = tmp_path / f"cut{len(cuts)}_{i}.wav"
                path.write_bytes(b"RIFF")
                clips.append(
                    {
                        "line": i + 1,
                        "text": "",
                        "start_time": i * 1000,
                        "end_time": i * 1000 + 900,
                        "filename": str(path),
                    }
                )
            return clips

        monkeypatch.setattr(cls, "cut_audio", cut_audio)
        monkeypatch.setattr(cls, "signal", lambda self, **kw: None)
        monkeypatch.setattr(cls._exec.retry, "stop", stop_after_attempt(2))
        monkeypatch.setattr(cls._exec.retry, "sleep", waits.append)
        recognizer = cls(
            detect_language="en",
            model_name="m",
            audio_file="a.wav",
            uuid="retry-clips",
            asr_wait=0,
        )
        return recognizer, waits

    return _start


@pytest.mark.parametrize("channel, failure, wait", CHANNELS)
class TestRetryFinishedClips:
    def test_retry_requests_only_the_unfinished_clips(
        self, start, channel, failure, wait
    ):
        service = Service({2: [failure()]})
        recognizer, waits = start(channel, service)

        result = recognizer._exec()

        assert service.requests == [0, 1, 2, 2, 3]
        assert waits == [wait]
        assert [(it["start_time"], it["text"]) for it in result] == [
            (i * 1000, f"text {i}") for i in range(CLIPS)
        ]

    def test_clip_without_speech_is_finished(self, start, channel, failure, wait):
        service = Service({0: [{"text": ""}], 2: [failure()]})
        recognizer, _ = start(channel, service)

        result = recognizer._exec()

        assert service.requests == [0, 1, 2, 2, 3]
        assert [it["text"] for it in result] == ["", "text 1", "text 2", "text 3"]

    def test_number_of_tries_is_unchanged(self, start, channel, failure, wait):
        service = Service({0: [failure(), failure(), failure()]})
        recognizer, waits = start(channel, service)

        with pytest.raises(RetryError):
            recognizer._exec()

        assert service.requests == [0, 0]
        assert waits == [wait]

    def test_no_request_after_the_task_was_stopped(
        self, start, monkeypatch, channel, failure, wait
    ):
        stopped = set()
        monkeypatch.setattr(app_cfg, "stoped_uuid_set", stopped)
        service = Service({1: [failure()]})
        recognizer, _ = start(channel, service)
        recognizer._exec.retry.sleep = lambda _: stopped.add(recognizer.uuid)

        assert recognizer._exec() is None
        assert service.requests == [0, 1]

    def test_new_task_starts_from_the_first_clip(self, start, channel, failure, wait):
        service = Service()
        start(channel, service)[0]._exec()
        start(channel, service)[0]._exec()

        assert service.requests == [0, 1, 2, 3] * 2


def test_error_that_must_not_be_retried(start):
    service = Service({1: [StopTask("stop")]})
    recognizer, waits = start(_openai, service)

    with pytest.raises(StopTask):
        recognizer._exec()

    assert service.requests == [0, 1]
    assert waits == []


def test_openai_requests_a_clip_with_unusable_text_again(start):
    service = Service({1: [{"text": ["a"]}]})
    recognizer, _ = start(_openai, service)

    result = recognizer._exec()

    assert service.requests == [0, 1, 1, 2, 3]
    assert [it["text"] for it in result] == [f"text {i}" for i in range(CLIPS)]


def test_openai_reports_a_clip_that_never_has_usable_text(start):
    service = Service({1: [{"text": ["a"]}, {"text": ["a"]}]})
    recognizer, _ = start(_openai, service)

    with pytest.raises(RetryError):
        recognizer._exec()

    assert service.requests == [0, 1, 1]


def test_openai_requests_a_clip_without_text_field_again_on_a_retry(start):
    service = Service({0: [{}], 2: [_server_error()]})
    recognizer, _ = start(_openai, service)

    result = recognizer._exec()

    assert service.requests == [0, 1, 2, 0, 2, 3]
    assert [it["text"] for it in result] == [f"text {i}" for i in range(CLIPS)]


def test_siliconflow_requests_skipped_clips_again_on_a_retry(start):
    service = Service({0: [BUSY], 2: ["timeout"]})
    recognizer, _ = start(_siliconflow_api, service)

    result = recognizer._exec()

    assert service.requests == [0, 1, 2, 0, 2, 3]
    assert [it["text"] for it in result] == [f"text {i}" for i in range(CLIPS)]


def test_siliconflow_keeps_finished_clips_if_the_retry_finishes_none(start):
    service = Service({3: ["timeout", BUSY]})
    recognizer, _ = start(_siliconflow_api, service)

    result = recognizer._exec()

    assert service.requests == [0, 1, 2, 3, 3]
    assert [it["text"] for it in result] == ["text 0", "text 1", "text 2", ""]
