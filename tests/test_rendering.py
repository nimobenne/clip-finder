import pytest

from clip_finder.rendering import ass_captions, escape_ass, padded_bounds
from clip_finder.transcript import Clip, Word


def test_padding_stops_before_neighbor_words():
    words = [Word(0, 0.98, "Before."), Word(1, 2, "This"),
             Word(2, 3, "ends."), Word(3.02, 4, "Next.")]
    clip = Clip(2, 2, 1, 3, "Manual test", "Manual test")
    assert padded_bounds(clip, words, 4) == pytest.approx((0.98, 3.02))


def test_ass_groups_use_relative_word_times_and_safe_area():
    words = [Word(10, 10.4, "Hello"), Word(10.5, 11, "world.")]
    text = ass_captions(words, 9.92, 11.08)
    assert "PlayResX: 1080" in text and "PlayResY: 1920" in text
    assert "0:00:00.08,0:00:01.08" in text
    assert "Hello world." in text
    assert "Default,Arial,64" in text
    assert "{\\" not in text


def test_split_word_pieces_stay_joined_in_captions():
    words = [Word(0, 1, "$100"), Word(1, 2, ",000"), Word(2, 3, "gluten"), Word(3, 4, "-free"),
             Word(4, 5, "is"), Word(5, 6, "50"), Word(6, 7, "%"), Word(7, 8, "R"),
             Word(8, 9, "&D.")]
    text = ass_captions(words, 0, 9)
    assert ",,$100,000 gluten-free is 50% R&D." in text


def test_ass_control_characters_cannot_inject_styles_or_new_events():
    assert escape_ass("a{\\pos(0,0)}\nb\\Nc") == "a(pos(0,0)) bNc"


def test_padding_never_includes_neighbor_word_with_overlapping_times():
    clip = Clip(1, 1, 0, 2, "Manual", "Manual")
    with pytest.raises(ValueError, match="overlap"):
        padded_bounds(clip, [Word(0, 2, "Ends."), Word(1.9, 3, "Next.")], 3)
