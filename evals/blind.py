"""Blind test: would the owner post this clip? Model picks are mixed with random clips."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

from clip_finder.picking import validate_saved_picks
from clip_finder.rendering import render
from clip_finder.sources import read_json, write_json
from clip_finder.transcript import Clip, Sentence, sentences_from

KEY = Path("data/blind/key.json")
VOTES = Path("data/blind/votes.json")


def random_clips(
    sentences: list[Sentence], taken: list[Clip], count: int, rng: random.Random,
) -> list[Clip]:
    """Sentence-aligned 20-75 second clips that touch neither a model pick nor each other."""
    options = [Clip(a.number, b.number, a.start, b.end, "Random", "Random")
               for i, a in enumerate(sentences) for b in sentences[i:]
               if 20 <= b.end - a.start <= 75]
    rng.shuffle(options)
    chosen: list[Clip] = []
    for clip in options:
        if len(chosen) == count:
            break
        if all(clip.end <= other.start or clip.start >= other.end for other in taken + chosen):
            chosen.append(clip)
    if len(chosen) < count:
        raise ValueError("Not enough room for random clips")
    return chosen


def choose_counts(available: dict[str, int], total: int, rng: random.Random) -> dict[str, int]:
    """At least one clip per video, then extra ones at random."""
    counts = dict.fromkeys(available, 1)
    while sum(counts.values()) < total:
        counts[rng.choice([v for v in counts if counts[v] < available[v]])] += 1
    return counts


def build(per_group: int, seed: int) -> None:
    if KEY.exists():
        raise ValueError(f"{KEY} exists; a blind test is already set up")
    rng = random.Random(seed)
    videos = [v for v in read_json(Path("data/videos.json")) if v["split"] == "test"]
    loaded: dict[str, Any] = {}
    for video in videos:
        transcript = read_json(Path(f"data/transcripts/{video['sha1']}.small.en.json"))
        sentences = sentences_from(transcript)
        stored = read_json(Path(f"data/picks/{video['sha1']}.json"))
        picks = validate_saved_picks(stored, sentences, video["sha1"])
        loaded[video["id"]] = (video, transcript, sentences, picks)
    counts = choose_counts({k: len(v[3]) for k, v in loaded.items()}, per_group, rng)
    rows: list[dict[str, Any]] = []
    for name, (video, transcript, sentences, picks) in loaded.items():
        chosen = [("model", c) for c in rng.sample(picks, counts[name])]
        chosen += [("random", c) for c in random_clips(sentences, picks, counts[name], rng)]
        folder = render(Path("media") / (name + video["extension"]), transcript,
                        [c for _, c in chosen], selection="blind-test")
        rows += [{"video": name, "group": group, "start_sentence": c.start_sentence,
                  "end_sentence": c.end_sentence, "start": c.start, "end": c.end,
                  "file": (folder / f"clip-{i:02}.mp4").as_posix()}
                 for i, (group, c) in enumerate(chosen, 1)]
    rng.shuffle(rows)
    write_json(KEY, {"seed": seed, "clips": [{"number": i, **r} for i, r in enumerate(rows, 1)]})
    print(f"Rendered {len(rows)} clips; the key is in {KEY}")


def score(key: list[dict[str, Any]], votes: dict[str, bool]) -> dict[str, dict[str, int]]:
    if set(votes) != {str(row["number"]) for row in key}:
        raise ValueError("Every clip needs exactly one vote")
    return {group: {"would_post": sum(votes[str(r["number"])] for r in key if r["group"] == group),
                    "clips": sum(r["group"] == group for r in key)}
            for group in ("model", "random")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "score"))
    parser.add_argument("--per-group", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if args.action == "build":
        build(args.per_group, args.seed)
    else:
        print(json.dumps(score(read_json(KEY)["clips"], read_json(VOTES)), indent=2))
