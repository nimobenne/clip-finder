from clip_finder.marking import mark_page


def test_marker_escapes_transcript_and_has_no_picks(tmp_path):
    video = tmp_path / "sample.webm"
    video.write_bytes(b"video")
    transcript = {"media_sha1": "a" * 40, "words": [
        {"start": 0, "end": 30, "text": "</script><script>alert(1)</script>."},
    ]}
    target = mark_page(video, transcript, tmp_path / "out")
    text = target.read_text(encoding="utf-8")
    assert "</script><script>alert(1)" not in text
    assert "<video" in text
    assert 'id="set-start"' in text and 'id="set-end"' in text
    assert 'id="export"' in text
    assert "data/marks/sample.json" in text
    assert "model" not in text.lower()
    assert 'src="../sample.webm"' in text
