import re
from collections import Counter
from pathlib import Path

from clip_finder.sources import read_json, verify_license


def test_dataset_has_ten_licensed_sources_and_fixed_split():
    videos = read_json(Path("data/videos.json"))
    assert len(videos) == 10
    assert Counter(v["split"] for v in videos) == {"dev": 3, "test": 7}
    assert len({v["id"] for v in videos}) == 10
    assert sum(v["size"] for v in videos) < 4_000_000_000
    for video in videos:
        verify_license(video["licence"])
        assert 300 <= video["duration"] <= 1500
        assert re.fullmatch(r"[0-9a-f]{40}", video["sha1"])
        assert video["author"] and video["attribution"] and video["title"]
        assert video["page_url"].startswith("https://commons.wikimedia.org/wiki/File:")
        assert video["download_url"].startswith("https://upload.wikimedia.org/")
        assert video["licence_api_url"].startswith("https://commons.wikimedia.org/w/api.php?")
        assert video["licence_url"].startswith("https://")
