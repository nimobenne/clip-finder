from pathlib import Path

import pytest

from clip_finder.framing import crop_commands, faceless_shots, follow, visual_problem


def test_each_shot_starts_on_its_own_largest_face_and_slides_use_the_centre():
    speaker, other = (0.8, 0.05), (0.2, 0.01)
    samples = [[other, speaker]] * 8 + [[(0.3, 0.04)]] * 8 + [[]] * 8
    path = follow(samples, [0.0, 2.0, 4.0], 0.3)
    first = [x for t, x in path if t < 2]
    second = [x for t, x in path if 2 <= t < 4]
    assert first == [0.8] * len(first)
    assert second == [0.3] * len(second)
    assert path[-1] == (4.0, 0.5)


@pytest.mark.parametrize(("seconds", "problem"), [
    ([30] * 20, "first second"), ([1] * 5 + [12] * 15, "only 25%"),
    ([1] * 14 + [12] * 6, None), ([3] * 20, None), ([0] * 20, "first second"),
])
def test_audience_stretches_are_a_problem_but_short_cutaways_are_not(
    monkeypatch, seconds, problem,
):
    # The first face is the biggest, and the others sit above it.
    samples = [[(0.5, 0.02, 0.8), *[(0.5, 0.01, 0.4)] * (count - 1)][:count]
               for count in seconds for _ in range(4)]
    monkeypatch.setattr("clip_finder.framing.face_centres", lambda *args: samples)
    found = visual_problem(Path("fake.webm"), 0, 20, (1920, 1080))
    assert found is None if problem is None else problem in found


def test_a_speaker_standing_above_seated_guests_is_not_a_crowd(monkeypatch):
    guests = [(x / 10, 0.01, 0.5) for x in range(6)]
    stage, audience = [(0.5, 0.02, 0.2), *guests], [(0.5, 0.02, 0.8), *guests]
    for faces, passes in ((stage, True), (audience, False)):
        monkeypatch.setattr("clip_finder.framing.face_centres",
                            lambda *args, faces=faces: [faces] * 80)
        assert (visual_problem(Path("fake.webm"), 0, 20, (1920, 1080)) is None) == passes


def test_only_faceless_shots_are_shown_whole():
    samples = [[(0.5, 0.1)]] * 8 + [[]] * 8
    assert faceless_shots(samples, [0.0, 2.0], 4.0) == [(2.0, 4.0)]


def test_small_moves_hold_still_and_large_moves_glide():
    still = follow([[(0.5 + 0.02 * (i % 2), 0.1)] for i in range(12)], [0.0], 0.3)
    assert len({x for _, x in still}) == 1
    walk = [x for _, x in follow([[(0.3, 0.1)]] * 4 + [[(0.5, 0.1)]] * 20, [0.0], 0.3)]
    assert walk[-1] == pytest.approx(0.5, abs=0.3 * 0.15)
    assert max(b - a for a, b in zip(walk, walk[1:], strict=False)) <= 0.3 * 0.6 / 4 + 1e-9


def test_commands_jump_at_cuts_and_stay_inside_the_picture():
    left, text = crop_commands([(0.0, 0.0), (2.0, 1.0)], [0.0, 2.0], 1920, 606)
    assert left == 0
    assert text == "1.995 crop x 1314;\n"
