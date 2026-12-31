"""Blind test: would you post this clip? Model picks are mixed with random or rule-based clips."""

import argparse
import json
import math
import random
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clip_finder.framing import visual_problem
from clip_finder.picking import LONGEST, SHORTEST, validate_saved_picks
from clip_finder.rendering import picture_size, render
from clip_finder.sources import read_json, write_json
from clip_finder.transcript import Clip, Sentence, sentences_from

FOLDER = Path("data/blind")
PAGE = Path(__file__).with_name("vote.html")
# Fixed before any vote. Changing these after seeing results would tune the opponent.
STRONG = set("never always secret mistake wrong first worst best nobody everyone why how".split())
WEAK_START = set("and but so because he she it they this that these those thank thanks well okay "
                 "now".split())


def allowed_clips(sentences: list[Sentence], label: str) -> list[Clip]:
    return [Clip(a.number, b.number, a.start, b.end, label, label)
            for i, a in enumerate(sentences) for b in sentences[i:]
            if SHORTEST <= b.end - a.start <= LONGEST]


def rule_clip(sentences: list[Sentence], look: Callable[[Clip], str | None]) -> Clip:
    """Best clip by simple text rules, with the same picture check as the model's picks.

    It may overlap the model's pick: keeping it away would make the rules look worse.
    """
    def points(clip: Clip) -> tuple[float, float, float]:
        opening = sentences[clip.start_sentence - 1].text.lower()
        words = re.findall(r"[a-z']+", opening)
        total = (bool(re.search(r"\d", opening)) + bool({"you", "your"} & set(words))
                 + bool(STRONG & set(words)) - 2 * bool(words and words[0] in WEAK_START)
                 - ("?" in sentences[clip.end_sentence - 1].text))
        return -total, abs(clip.end - clip.start - 35), clip.start

    for clip in sorted(allowed_clips(sentences, "Rules"), key=points):
        if not look(clip):
            return clip
    raise ValueError("No clip passes the picture check")


def random_clips(
    sentences: list[Sentence], taken: list[Clip], count: int, rng: random.Random,
) -> list[Clip]:
    """Sentence-aligned clips of an allowed length, clear of model picks and each other."""
    options = allowed_clips(sentences, "Random")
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


def build(split: str, seed: int, against: str = "random") -> None:
    """One best model pick and one other clip per video, so no speaker decides the score."""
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
        path = Path("media") / (name + video["extension"])
        other = random_clips(sentences, picks, 1, rng)[0] if against == "random" else rule_clip(
            sentences, lambda c, path=path: visual_problem(  # type: ignore[misc]
                path, c.start, c.end - c.start, picture_size(path)))
        chosen = [("model", picks[0]), (against, other)]
        rng.shuffle(chosen)
        folder = render(path, transcript,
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
            for group in sorted({r["group"] for r in key})}


def luck(result: dict[str, dict[str, int]]) -> float:
    """Fisher's exact test, one-sided: the chance of the model leading by this much by luck."""
    a, n = result["model"]["would_post"], result["model"]["clips"]
    (b, m), = [(v["would_post"], v["clips"]) for k, v in result.items() if k != "model"]
    ways = sum(math.comb(n, i) * math.comb(m, a + b - i) for i in range(a, min(n, a + b) + 1))
    return ways / math.comb(n + m, a + b)


def score_all(key: list[dict[str, Any]], voters: list[dict[str, bool]]) -> dict[str, Any]:
    """Each voter apart, then the majority per clip, which needs an odd number of voters."""
    if len(voters) % 2 == 0:
        raise ValueError("Use an odd number of voters, so every clip has a majority")
    each = [score(key, votes) for votes in voters]
    together = score(key, {n: sum(v[n] for v in voters) * 2 > len(voters) for n in voters[0]})
    return {"voters": each, "majority": together, "chance_by_luck": round(luck(together), 3)}


def make_page(split: str, output: Path = Path("out/blind")) -> Path:
    """A voting page beside renamed copies of the clips. It holds nothing from the key."""
    clips = read_json(FOLDER / split / "key.json")["clips"]
    folder = output / split
    folder.mkdir(parents=True, exist_ok=True)
    for row in clips:
        shutil.copyfile(row["file"], folder / f"{row['number']:02}.mp4")
    page = PAGE.read_text(encoding="utf-8")
    page = page.replace("__SPLIT__", json.dumps(split)).replace("__COUNT__", str(len(clips)))
    (folder / "index.html").write_text(page, encoding="utf-8")
    return folder / "index.html"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("build", "page", "score"))
    parser.add_argument("--split", default="test2")
    parser.add_argument("--seed", type=int, default=20261223)
    parser.add_argument("--against", choices=("random", "rules"), default="random")
    args = parser.parse_args()
    if args.action == "build":
        build(args.split, args.seed, args.against)
    elif args.action == "page":
        print(make_page(args.split))
    else:
        print(json.dumps(score_all(
            read_json(FOLDER / args.split / "key.json")["clips"],
            [read_json(p) for p in sorted((FOLDER / args.split).glob("votes*.json"))]), indent=2))
