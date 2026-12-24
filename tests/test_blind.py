import random

import pytest

from clip_finder.transcript import Clip, Sentence
from evals.blind import random_clips, score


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
