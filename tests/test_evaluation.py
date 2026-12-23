import pytest

from clip_finder.transcript import Sentence
from evals.score import evaluate, iou, loudest_windows, match, random_windows, valid_windows


def test_iou_and_one_to_one_matching():
    assert iou((0, 30), (10, 40)) == 0.5
    assert len(match([(0, 30), (0, 30)], [(0, 30)])) == 1
    assert match([(0, 10)], [(20, 30)]) == []


def test_matching_maximizes_cardinality_instead_of_greedy_iou():
    # First pick can match both marks; second can match only the first.
    assert len(match([(5, 35), (0, 20)], [(0, 30), (15, 45)])) == 2


def sentences():
    return [Sentence(i + 1, i, i, i * 10, (i + 1) * 10, "Sentence.") for i in range(20)]


def test_random_baseline_is_seeded_and_valid_without_overlap():
    windows = valid_windows(sentences())
    first = random_windows(windows, 3, seed=42)
    assert first == random_windows(windows, 3, seed=42)
    assert len(first) == 3
    assert all(20 <= b - a <= 75 for a, b in first)
    assert all(a[1] <= b[0] for a, b in zip(first, first[1:], strict=False))


def test_loudest_baseline_uses_whole_window_energy():
    windows = [(0.0, 20.0), (10.0, 30.0), (30.0, 50.0)]
    # First twenty seconds are loud; middle window has only ten loud seconds.
    energy = [9.0] * 20 + [1.0] * 30
    assert loudest_windows(windows, energy, 1.0, 2) == [(0, 20), (30, 50)]


def test_eval_refuses_missing_marks_before_reading_picks(tmp_path):
    with pytest.raises(ValueError, match="marks.*missing|Missing.*marks"):
        evaluate([{"id": "test", "split": "test", "sha1": "a" * 40}], tmp_path,
                 tmp_path / "media")


def test_empty_baseline_candidates_fail_clearly():
    with pytest.raises(ValueError, match="nonoverlapping"):
        random_windows([(0, 30)], 3, 1)


def test_baselines_do_not_strand_short_fragments_when_five_windows_fit():
    sparse = [Sentence(i * 4 + j + 1, i * 4 + j, i * 4 + j,
                       offset + j * 15, offset + (j + 1) * 15, "Fake test sentence.")
              for i, offset in enumerate((0, 170, 340)) for j in range(4)]
    windows = valid_windows(sparse)
    energy = [1.0] * 400
    for offset in (0, 170, 340):
        energy[offset + 15:offset + 45] = [9.0] * 30
    loud = loudest_windows(windows, energy, 1, 5)
    assert len(loud) == 5
    assert all(a[1] <= b[0] for a, b in zip(loud, loud[1:], strict=False))
    for seed in range(200):
        assert len(random_windows(windows, 5, seed)) == 5
