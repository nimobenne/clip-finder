import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from clip_finder.picking import pick
from clip_finder.sources import read_json, write_json
from clip_finder.transcript import Clip, Sentence, sentences_from
from evals.blind import (
    build,
    make_page,
    random_clips,
    rule_clip,
    run_settings,
    score,
    score_all,
)


def test_build_saves_the_settings_and_cost_of_each_pick(tmp_path, monkeypatch):
    digest = "a" * 40
    transcript = {"words": [{"start": i * 10, "end": i * 10 + 10, "text": f"Sentence{i + 1}."}
                            for i in range(15)]}
    reply = {"clips": [{"start_sentence": 1, "end_sentence": 3, "title": "Fake", "reason": "Fake",
                        "hook": "Sentence1", "turn": "Sentence2", "payoff": "Sentence3",
                        "score": 5}]}
    usage = SimpleNamespace(input_tokens=1000, output_tokens=2000,
                            input_tokens_details=SimpleNamespace(cached_tokens=0))
    client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
        status="completed", output_text=json.dumps(reply), usage=usage)))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLIP_FINDER_EFFORT", "high")
    monkeypatch.setattr("evals.blind.render", lambda *args, **kwargs: Path("out/fake"))
    write_json(Path("data/videos.json"), [
        {"id": "fake", "split": "new", "sha1": digest, "extension": ".webm"}])
    write_json(Path(f"data/transcripts/{digest}.small.en.json"), transcript)
    pick(sentences_from(transcript), digest, client=client)
    build("new", 1)
    key = read_json(Path("data/blind/new/key.json"))
    assert key["picking"] == [{"video": "fake", "model": "gpt-6-luna", "effort": "high",
                               "cost_usd": pytest.approx(0.0011)}]
    assert len(key["clips"]) == 2


def test_build_lists_every_run_of_the_split(tmp_path, monkeypatch):
    used, none = "a" * 40, "b" * 40
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("evals.blind.render", lambda *args, **kwargs: Path("out/fake"))
    write_json(Path("data/videos.json"), [
        {"id": "used", "split": "new", "sha1": used, "extension": ".webm"},
        {"id": "none", "split": "new", "sha1": none, "extension": ".webm"},
        {"id": "other", "split": "old", "sha1": "c" * 40, "extension": ".webm"}])
    words = [{"start": i * 10, "end": i * 10 + 10, "text": f"Sentence{i + 1}."} for i in range(15)]
    write_json(Path(f"data/transcripts/{used}.small.en.json"), {"words": words})
    write_json(Path(f"data/picks/{used}.json"), {"run_id": "r1"})
    monkeypatch.setattr("evals.blind.validate_saved_picks",
                        lambda *args: [Clip(1, 3, 0, 30, "", "")])
    for run_id, digest, status, cost in [
            ("r1", used, "succeeded", 0.01), ("r2", used, "failed", 0.02),
            ("r3", none, "failed", None), ("r4", none, "started", 0.0),
            ("r5", "c" * 40, "succeeded", 0.5)]:
        write_json(Path(f"data/runs/{run_id}.json"), {
            "media_sha1": digest, "status": status, "model": "m", "effort": "low",
            "cost_usd": cost})
    build("new", 1)
    key = read_json(Path("data/blind/new/key.json"))
    assert [(r["run_id"], r["video"], r["status"], r["cost_usd"]) for r in key["runs"]] == [
        ("r1", "used", "succeeded", 0.01), ("r2", "used", "failed", 0.02),
        ("r3", "none", "failed", "unknown"), ("r4", "none", "started", "unknown")]
    assert key["runs"][0]["model"] == "m" and key["runs"][0]["effort"] == "low"


def test_missing_cost_is_saved_as_unknown_not_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_json(Path("data/runs/old.json"), {"model": "gpt-6-luna", "cost_usd": None})
    assert run_settings("old") == {"model": "gpt-6-luna", "effort": "unknown",
                                   "cost_usd": "unknown"}
    assert set(run_settings("gone").values()) == {"unknown"}


def test_a_request_with_no_reply_has_unknown_cost(tmp_path):
    def fail(**kwargs):
        raise TimeoutError("no reply")

    client = SimpleNamespace(responses=SimpleNamespace(create=fail))
    with pytest.raises(TimeoutError):
        pick([Sentence(1, 0, 0, 0.0, 30.0, "Text.")], "a" * 40, data=tmp_path, client=client)
    [run] = (tmp_path / "runs").iterdir()
    assert read_json(run)["cost_usd"] is None


def test_random_clips_avoid_picks_and_each_other():
    sentences = [Sentence(i + 1, i, i, i * 10.0, i * 10.0 + 10, "Text.") for i in range(40)]
    pick = Clip(5, 9, 40, 90, "", "")
    clips = sorted([pick, *random_clips(sentences, [pick], 3, random.Random(1))],
                   key=lambda c: c.start)
    assert len(clips) == 4
    assert all(a.end <= b.start for a, b in zip(clips, clips[1:], strict=False))


def test_score_counts_votes_per_group_and_refuses_gaps():
    key = [{"number": 1, "group": "model"}, {"number": 2, "group": "random"}]
    assert score(key, {"1": True, "2": False}) == {
        "model": {"would_post": 1, "clips": 1}, "random": {"would_post": 0, "clips": 1}}
    with pytest.raises(ValueError, match="vote"):
        score(key, {"1": True})


def test_rules_prefer_a_strong_opening_and_respect_the_picture_check():
    texts = ["So this is it.", "You make 3 mistakes.", "Then it ends.", "Plain words here.",
             "More plain words.", "The end."]
    sentences = [Sentence(i + 1, i, i, i * 12.0, i * 12.0 + 12, t) for i, t in enumerate(texts)]
    assert rule_clip(sentences, lambda clip: None).start_sentence == 2
    assert rule_clip(sentences, lambda clip: "no face" if clip.start_sentence == 2 else None
                     ).start_sentence != 2
    with pytest.raises(ValueError, match="picture"):
        rule_clip(sentences, lambda clip: "no face")


def test_several_voters_are_scored_by_majority():
    key = [{"number": n, "group": "model" if n <= 3 else "rules"} for n in range(1, 7)]
    yes = {str(n): n <= 3 for n in range(1, 7)}
    result = score_all(key, [yes, yes, dict.fromkeys(yes, False)])
    assert result["majority"]["model"]["would_post"] == 3
    assert result["majority"]["rules"]["would_post"] == 0
    assert result["chance_by_luck"] == 0.05
    with pytest.raises(ValueError, match="odd"):
        score_all(key, [yes, yes])


@pytest.mark.parametrize(("split", "chance"), [("test", 0.328), ("test2", 0.085)])
def test_published_results_can_be_reproduced(split, chance):
    folder = Path("data/blind") / split
    result = score_all(read_json(folder / "key.json")["clips"], [read_json(folder / "votes.json")])
    assert result["chance_by_luck"] == chance


def test_voting_page_does_not_reveal_the_groups(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("secret-video.mp4").write_bytes(b"clip")
    write_json(Path("data/blind/new/key.json"), {"clips": [
        {"number": 1, "group": "model", "video": "secret-video", "file": "secret-video.mp4"}]})
    page = make_page("new")
    assert (page.parent / "01.mp4").read_bytes() == b"clip"
    text = page.read_text(encoding="utf-8")
    assert "model" not in text and "secret-video" not in text and "__" not in text
