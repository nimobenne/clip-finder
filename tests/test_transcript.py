
import pytest

from clip_finder.transcript import Sentence, Word, split_sentences, transcribe


def test_sentence_numbers_keep_word_boundaries_and_abbreviations():
    words = [Word(0, 1, "Dr."), Word(1, 2, "Smith"), Word(2, 3, "speaks."),
             Word(3.2, 4, "Hello!"), Word(4, 5, "Unfinished")]
    sentences = split_sentences(words)
    assert sentences == [Sentence(1, 0, 2, 0, 3, "Dr. Smith speaks."),
                         Sentence(2, 3, 3, 3.2, 4, "Hello!")]


def test_transcript_cache_keys_include_hash_and_model(tmp_path, monkeypatch):
    video = tmp_path / "sample.webm"
    video.write_bytes(b"a")
    from types import SimpleNamespace

    calls = []

    class FakeWhisperModel:
        def __init__(self, model, **kwargs):
            calls.append((model, kwargs))

        def transcribe(self, path, **kwargs):
            word = SimpleNamespace(start=0.0, end=1.0, word=" Hello.")
            return iter([SimpleNamespace(words=[word])]), SimpleNamespace(duration=2.0)

    monkeypatch.setattr("faster_whisper.WhisperModel", FakeWhisperModel)
    first = transcribe(video, "tiny.en", tmp_path / "transcripts")
    assert transcribe(video, "tiny.en", tmp_path / "transcripts") == first
    assert len(calls) == 1
    assert calls[0][1]["compute_type"] == "int8"
    assert calls[0][1]["device"] == "cpu"
    video.write_bytes(b"b")
    assert transcribe(video, "tiny.en", tmp_path / "transcripts") != first
    assert len(calls) == 2


def test_bad_word_times_rejected():
    with pytest.raises(ValueError, match="timing"):
        split_sentences([Word(3, 1, "Bad.")])


def test_faster_whisper_can_decode_audio_with_locked_pyav(tmp_path):
    import wave

    from faster_whisper.audio import decode_audio

    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * 16000)
    assert len(decode_audio(str(path))) == 16000
