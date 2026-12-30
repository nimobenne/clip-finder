import sys

import pytest
from openai import OpenAIError

from clip_finder.cli import main
from clip_finder.sources import write_json


def test_api_configuration_failure_is_a_clear_cli_error(tmp_path, monkeypatch, capsys):
    video = tmp_path / "fake-test.webm"
    video.write_bytes(b"fake video fixture")
    transcript = tmp_path / "fake-transcript.json"
    write_json(transcript, {"media_sha1": "a" * 40,
                            "words": [{"start": 0, "end": 30, "text": "Fake test sentence."}]})
    monkeypatch.setattr("clip_finder.cli.check_english", lambda path: None)
    monkeypatch.setattr("clip_finder.cli.transcribe", lambda *args: transcript)

    def fake_missing_key(*args, **kwargs):
        raise OpenAIError("No API credential supplied (fake test error)")

    monkeypatch.setattr("clip_finder.cli.pick", fake_missing_key)
    monkeypatch.setattr(sys, "argv", ["clip-finder", "make", str(video)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert "Error: No API credential supplied" in capsys.readouterr().err
