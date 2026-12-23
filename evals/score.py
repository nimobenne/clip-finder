"""One-to-one temporal IoU scoring and sentence-aligned baselines."""

import math
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from clip_finder.picking import validate_saved_picks
from clip_finder.sources import file_hash, read_json
from clip_finder.transcript import Sentence, sentences_from

Window = tuple[float, float]


def iou(left: Window, right: Window) -> float:
    intersection = max(0.0, min(left[1], right[1]) - max(left[0], right[0]))
    union = max(left[1], right[1]) - min(left[0], right[0])
    return intersection / union if union > 0 else 0.0


def match(picks: list[Window], marks: list[Window]) -> list[tuple[int, int]]:
    """Maximum-cardinality bipartite matching; each pick and mark count at most once."""
    owners: dict[int, int] = {}

    def augment(pick: int, seen: set[int]) -> bool:
        neighbors = sorted(
            range(len(marks)), key=lambda m: iou(picks[pick], marks[m]), reverse=True,
        )
        for mark in neighbors:
            if mark in seen or iou(picks[pick], marks[mark]) < 0.5:
                continue
            seen.add(mark)
            if mark not in owners or augment(owners[mark], seen):
                owners[mark] = pick
                return True
        return False

    for index in range(len(picks)):
        augment(index, set())
    return sorted((pick, mark) for mark, pick in owners.items())


def valid_windows(sentences: list[Sentence]) -> list[Window]:
    windows = []
    for i, first in enumerate(sentences):
        for last in sentences[i:]:
            duration = last.end - first.start
            if duration > 75:
                break
            if duration >= 20:
                windows.append((first.start, last.end))
    return windows


def nonoverlapping(windows: list[Window], count: int) -> list[Window]:
    chosen: list[Window] = []
    by_end = sorted(enumerate(windows), key=lambda item: (item[1][1], item[1][0]))

    def fits(candidate: Window, selected: list[Window]) -> bool:
        return all(candidate[1] <= w[0] or candidate[0] >= w[1] for w in selected)

    for index, candidate in enumerate(windows):
        if not fits(candidate, chosen):
            continue
        trial = [*chosen, candidate]
        needed = count - len(trial)
        if needed == 0:
            return sorted(trial)
        # Earliest-finish packing proves the remaining ranked candidates can complete the set.
        possible = 0
        last_end = -math.inf
        for rank, window in by_end:
            if rank <= index or window[0] < last_end or not fits(window, trial):
                continue
            possible += 1
            last_end = window[1]
            if possible >= needed:
                chosen = trial
                break
    raise ValueError(f"Cannot find {count} nonoverlapping valid windows")


def random_windows(windows: list[Window], count: int, seed: int) -> list[Window]:
    shuffled = list(windows)
    random.Random(seed).shuffle(shuffled)
    return nonoverlapping(shuffled, count)


def loudest_windows(
    windows: list[Window], energy: list[float], step: float, count: int,
) -> list[Window]:
    prefix = [0.0]
    for value in energy:
        prefix.append(prefix[-1] + value)

    def score(window: Window) -> float:
        start = max(0, min(len(energy), int(window[0] / step)))
        end = max(start + 1, min(len(energy), math.ceil(window[1] / step)))
        return (prefix[end] - prefix[start]) / (end - start)

    return nonoverlapping(sorted(windows, key=lambda w: (-score(w), w)), count)


def audio_energy(video: Path) -> list[float]:
    import numpy as np

    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-i", str(video),
        "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1",
    ], capture_output=True, check=False)
    if result.returncode:
        raise ValueError(f"Audio decoding failed: {result.stderr.decode(errors='replace')[-1000:]}")
    samples = np.frombuffer(result.stdout, dtype="<f4")
    # 100 ms mean-square energy bins; no model or network access.
    bins = len(samples) // 800
    if not bins:
        raise ValueError("Video contains no usable audio")
    energy: list[float] = (samples[:bins * 800].reshape(bins, 800) ** 2).mean(axis=1).tolist()
    if bins * 800 < len(samples):
        energy.append(float((samples[bins * 800:] ** 2).mean()))
    return energy


def metrics(windows: list[Window], marks: list[Window]) -> dict[str, Any]:
    pairs = match(windows, marks)
    hit_marks = {m for _, m in pairs}
    return {
        "matches": len(pairs), "picks": len(windows), "marks": len(marks),
        "precision": len(pairs) / len(windows) if windows else 0.0,
        "recall": len(pairs) / len(marks) if marks else 0.0,
        "misses": [i for i in range(len(marks)) if i not in hit_marks],
    }


def load_marks(path: Path, digest: str, sentences: list[Sentence]) -> list[dict[str, Any]]:
    data = read_json(path)
    if not isinstance(data, dict) or data.get("media_sha1") != digest:
        raise ValueError(f"Marks have the wrong media hash: {path}")
    rows = data.get("marks")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"Marks must contain at least one owner-marked moment: {path}")
    result = []
    for row in rows:
        start, end = row.get("start_sentence"), row.get("end_sentence")
        if (type(start) is not int or type(end) is not int
                or not 1 <= start <= end <= len(sentences)):
            raise ValueError(f"Invalid marked sentence range: {path}")
        first, last = sentences[start - 1], sentences[end - 1]
        if not 20 <= last.end - first.start <= 75:
            raise ValueError(f"Marked moments must span 20-75 seconds: {path}")
        if row.get("start") != first.start or row.get("end") != last.end:
            raise ValueError(f"Marked times disagree with sentence boundaries: {path}")
        if not isinstance(row.get("reason"), str) or not row["reason"].strip():
            raise ValueError(f"Each mark needs an owner-written reason: {path}")
        result.append(row)
    return result


def evaluate(
    catalog: list[dict[str, Any]], data: Path = Path("data"), media: Path = Path("media"),
    draws: int = 200, whisper_model: str = "small.en",
) -> dict[str, Any]:
    tests = [v for v in catalog if v["split"] == "test"]
    missing = [v["id"] for v in tests if not (data / "marks" / f"{v['id']}.json").is_file()]
    if missing:
        raise ValueError("Missing owner marks: " + ", ".join(missing))
    if not tests or draws < 1:
        raise ValueError("Evaluation needs test videos and at least one random draw")
    report: dict[str, Any] = {"videos": [], "random_draws": draws, "iou_threshold": 0.5}
    for video in tests:
        digest, video_id = video["sha1"], video["id"]
        transcript = read_json(data / "transcripts" / f"{digest}.{whisper_model}.json")
        if transcript["media_sha1"] != digest:
            raise ValueError(f"Wrong transcript hash: {video_id}")
        sentences = sentences_from(transcript)
        marks = load_marks(data / "marks" / f"{video_id}.json", digest, sentences)
        mark_windows = [(m["start"], m["end"]) for m in marks]
        picked = read_json(data / "picks" / f"{digest}.json")
        clips = validate_saved_picks(picked, sentences, digest)
        run = read_json(data / "runs" / f"{picked['run_id']}.json")
        if (run["status"] != "succeeded" or run["media_sha1"] != digest
                or run.get("sentences_sha1") != picked["sentences_sha1"]):
            raise ValueError(f"Picks need a successful usage record: {video_id}")
        windows = valid_windows(sentences)
        started = time.perf_counter()
        random_scores = [metrics(random_windows(windows, len(clips), seed), mark_windows)
                         for seed in range(draws)]
        random_seconds = time.perf_counter() - started
        path = media / (video_id + video["extension"])
        if file_hash(path) != digest:
            raise ValueError(f"Wrong media hash: {video_id}")
        started = time.perf_counter()
        loud = loudest_windows(windows, audio_energy(path), 0.1, len(clips))
        loud_seconds = time.perf_counter() - started
        scores = metrics([(c.start, c.end) for c in clips], mark_windows)
        scores["misses"] = [marks[i] for i in scores["misses"]]
        loud_score = metrics(loud, mark_windows)
        loud_score["misses"] = [marks[i] for i in loud_score["misses"]]
        shared_seconds = transcript.get("processing_seconds", 0)
        report["videos"].append({
            "id": video_id, "model": {
                **scores, "cost_usd": run["cost_usd"], "seconds": run["latency_seconds"],
                "clips": [asdict(c) for c in clips],
            }, "random": {
                **{key: sum(s[key] for s in random_scores) / draws
                   for key in ("matches", "picks", "marks", "recall", "precision")},
                "cost_usd": 0, "seconds": random_seconds / draws,
                "total_draw_seconds": random_seconds,
                "misses": [{**m, "miss_fraction": sum(i in s["misses"]
                           for s in random_scores) / draws} for i, m in enumerate(marks)],
            }, "loudest": {**loud_score, "cost_usd": 0, "seconds": loud_seconds, "clips": loud},
            "shared_transcription_seconds": shared_seconds,
        })
    report["totals"] = {}
    for method in ("model", "random", "loudest"):
        sums = {key: sum(v[method][key] for v in report["videos"])
                for key in ("matches", "picks", "marks", "cost_usd", "seconds")}
        report["totals"][method] = {
            **sums, "recall": sums["matches"] / sums["marks"],
            "precision": sums["matches"] / sums["picks"],
        }
    return report
