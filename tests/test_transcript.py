
import pytest

from clip_finder.transcript import Sentence, Word, check_english, split_sentences, transcribe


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


@pytest.mark.parametrize(("second_window", "speech", "rejected"), [
    (("es", 0.9), True, True), (("es", 0.6), True, False),
    (("nn", 0.9), False, False), (("en", 0.9), True, False),
])
def test_clear_second_language_is_rejected_with_its_time(
    monkeypatch, tmp_path, second_window, speech, rejected,
):
    video = tmp_path / "fake.webm"
    video.write_bytes(b"fake")
    class FakeWhisperModel:
        def __init__(self, model, **kwargs):
            pass

        def detect_language(self, window):
            return (*(second_window if window[0] else ("en", 0.99)), [])

    monkeypatch.setattr("faster_whisper.WhisperModel", FakeWhisperModel)
    monkeypatch.setattr("faster_whisper.audio.decode_audio",
                        lambda path: [0] * 15 * 16000 + [1] * 5 * 16000)
    monkeypatch.setattr("faster_whisper.vad.get_speech_timestamps",
                        lambda window: speech or not window[0])
    if rejected:
        with pytest.raises(ValueError, match=r"another language \(es\) around 0:15"):
            check_english(video, tmp_path / "passed")
    else:
        check_english(video, tmp_path / "passed")


def test_only_a_finished_language_check_is_remembered(monkeypatch, tmp_path):
    video = tmp_path / "fake.webm"
    video.write_bytes(b"a")
    heard = []
    answers = []

    class FakeWhisperModel:
        def __init__(self, model, **kwargs):
            pass

        def detect_language(self, window):
            heard.append(1)
            answer = answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer, 0.99, []

    monkeypatch.setattr("faster_whisper.WhisperModel", FakeWhisperModel)
    monkeypatch.setattr("faster_whisper.audio.decode_audio", lambda path: [0] * 30 * 16000)
    monkeypatch.setattr("faster_whisper.vad.get_speech_timestamps", lambda window: True)

    def windows_heard(*replies):
        heard.clear()
        answers[:] = replies
        try:
            check_english(video, tmp_path / "passed")
        except (ValueError, KeyboardInterrupt):
            pass
        return len(heard)

    assert windows_heard("en", "es") == 2
    assert windows_heard("en", KeyboardInterrupt()) == 2
    assert windows_heard("en", "en") == 2  # Neither bad run was remembered.
    assert windows_heard() == 0
    video.write_bytes(b"b")
    assert windows_heard("en", "en") == 2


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
