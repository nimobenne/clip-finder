"""CPU transcription, content-addressed caches and numbered sentence boundaries."""

import math
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from clip_finder.sources import file_hash, read_json, write_json


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Sentence:
    number: int
    first_word: int
    last_word: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Clip:
    start_sentence: int
    end_sentence: int
    start: float
    end: float
    title: str
    reason: str


def split_sentences(words: list[Word]) -> list[Sentence]:
    sentences: list[Sentence] = []
    first = 0
    previous_start = 0.0
    for index, word in enumerate(words):
        if not (math.isfinite(word.start) and math.isfinite(word.end)
                and 0 <= word.start <= word.end and word.start >= previous_start):
            raise ValueError("Invalid word timing in transcript")
        previous_start = word.start
        text = word.text.strip()
        abbreviation = bool(re.fullmatch(r"(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc)\.|[A-Z]\.", text))
        if re.search(r"[.!?][\"'\u2019\u201d)]*$", text) and not abbreviation:
            sentences.append(Sentence(
                len(sentences) + 1, first, index, words[first].start, word.end,
                " ".join(w.text.strip() for w in words[first:index + 1]),
            ))
            first = index + 1
    return sentences


def sentences_from(data: dict[str, Any]) -> list[Sentence]:
    words = [Word(**word) for word in data["words"]]
    return split_sentences(words)


def transcribe(
    video: Path, model: str = "small.en", folder: Path = Path("data/transcripts"),
) -> Path:
    if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Use a Whisper model name such as small.en or tiny.en")
    digest = file_hash(video)
    target = folder / f"{digest}.{model}.json"
    if target.exists():
        cached = read_json(target)
        if cached.get("media_sha1") != digest or cached.get("model") != model:
            raise ValueError(f"Invalid transcript cache: {target}")
        sentences_from(cached)
        return target
    from faster_whisper import WhisperModel

    started = time.perf_counter()
    engine = WhisperModel(
        model, device="cpu", compute_type="int8", cpu_threads=4, num_workers=1,
        download_root=".cache/whisper", use_auth_token=False,
    )
    segments, info = engine.transcribe(
        str(video), language="en", word_timestamps=True, vad_filter=True, beam_size=5,
        condition_on_previous_text=False,
    )
    words = [Word(float(w.start), float(w.end), w.word.strip())
             for segment in segments for w in (segment.words or []) if w.word.strip()]
    sentences = split_sentences(words)
    if not sentences:
        raise ValueError("No complete English sentences found; no transcript written")
    credits = None
    catalog = Path("data/videos.json")
    if catalog.exists():
        credits = next(({
            "title": v["title"], "page_url": v["page_url"], "author": v["author"],
            "licence": v["licence"], "licence_url": v["licence_url"],
            "attribution": v["attribution"], "changes": "Automatic English speech transcription.",
        } for v in read_json(catalog) if v["sha1"] == digest), None)
    write_json(target, {
        "version": 1, "media_sha1": digest, "video_id": video.stem, "model": model,
        "language": "en", "duration": info.duration, "credits": credits,
        "processing_seconds": round(time.perf_counter() - started, 3),
        "words": [asdict(word) for word in words],
        "sentences": [asdict(sentence) for sentence in sentences],
    })
    return target
