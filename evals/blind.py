"""Blind test: would the owner post this clip? Model picks are mixed with random clips."""

import argparse
import json
import random
from pathlib import Path
from typing import Any

from clip_finder.picking import LONGEST, SHORTEST, validate_saved_picks
from clip_finder.rendering import render
from clip_finder.sources import read_json, write_json
from clip_finder.transcript import Clip, Sentence, sentences_from

FOLDER = Path("data/blind")


def random_clips(
    sentences: list[Sentence], taken: list[Clip], count: int, rng: random.Random,
) -> list[Clip]:
    """Sentence-aligned clips of an allowed length, clear of model picks and each other."""
    options = [Clip(a.number, b.number, a.start, b.end, "Random", "Random")
               for i, a in enumerate(sentences) for b in sentences[i:]
               if SHORTEST <= b.end - a.start <= LONGEST]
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


def run_settings(run_id: str) -> dict[str, Any]:
    """What the pick used. Anything its run record does not hold is "unknown", never 0."""
    path = Path(f"data/runs/{run_id}.json")
    run = read_json(path) if path.is_file() else {}
    return {k: "unknown" if run.get(k) is None else run[k]
            for k in ("model", "effort", "cost_usd")}


def split_runs(videos: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every run on these videos, used or not. No total: one unknown cost would make it wrong."""
    names = {v["sha1"]: v["id"] for v in videos}
    rows = []
    for path in sorted(Path("data/runs").glob("*.json")):
        run = read_json(path)
        if run.get("media_sha1") not in names:
            continue
        status = run.get("status") or "unknown"
        row = {"run_id": path.stem, "video": names[run["media_sha1"]], "status": status,
               **run_settings(path.stem)}
        if status == "started":  # Never finished: a sent request may be missing from its cost.
            row["cost_usd"] = "unknown"
        rows.append(row)
    return rows


def build(split: str, seed: int) -> None:
    """One best model pick and one random clip per video, so no speaker decides the score."""
    key = FOLDER / split / "key.json"
    if key.exists():
        raise ValueError(f"{key} exists; a blind test is already set up")
    rng = random.Random(seed)
    videos = [v for v in read_json(Path("data/videos.json")) if v["split"] == split]
    rows: list[dict[str, Any]] = []
    picking: list[dict[str, Any]] = []
    for video in videos:
        name = video["id"]
        if not Path(f"data/picks/{video['sha1']}.json").is_file():
            print(f"Skipped {name}: the model found no clip worth posting")
            continue
        transcript = read_json(Path(f"data/transcripts/{video['sha1']}.small.en.json"))
        sentences = sentences_from(transcript)
        stored = read_json(Path(f"data/picks/{video['sha1']}.json"))
        picks = validate_saved_picks(stored, sentences, video["sha1"])
        picking.append({"video": name, **run_settings(stored["run_id"])})
        chosen = [("model", picks[0]), ("random", random_clips(sentences, picks, 1, rng)[0])]
        rng.shuffle(chosen)
        folder = render(Path("media") / (name + video["extension"]), transcript,
                        [c for _, c in chosen], selection="blind-test")
        rows += [{"video": name, "group": group, "start_sentence": c.start_sentence,
                  "end_sentence": c.end_sentence, "start": c.start, "end": c.end,
                  "file": (folder / f"clip-{i:02}.mp4").as_posix()}
                 for i, (group, c) in enumerate(chosen, 1)]
    rng.shuffle(rows)
    write_json(key, {"seed": seed, "picking": picking, "runs": split_runs(videos),
                     "clips": [{"number": i, **r} for i, r in enumerate(rows, 1)]})
    print(f"Rendered {len(rows)} clips; the key is in {key}")


def score(key: list[dict[str, Any]], votes: dict[str, bool]) -> dict[str, dict[str, int]]:
    if set(votes) != {str(row["number"]) for row in key}:
        raise ValueError("Every clip needs exactly one vote")
    return {group: {"would_post": sum(votes[str(r["number"])] for r in key if r["group"] == group),
                    "clips": sum(r["group"] == group for r in key)}
            for group in ("model", "random")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "score"))
    parser.add_argument("--split", default="test2")
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if args.action == "build":
        build(args.split, args.seed)
    else:
        print(json.dumps(score(read_json(FOLDER / args.split / "key.json")["clips"],
                               read_json(FOLDER / args.split / "votes.json")), indent=2))
