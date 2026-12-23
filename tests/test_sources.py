import hashlib
import io
import json

import pytest

from clip_finder.sources import fetch, verify_license


@pytest.mark.parametrize("name", ["Public domain", "CC0", "CC BY 3.0", "CC BY-SA 4.0"])
def test_allowed_licenses(name):
    verify_license(name)


@pytest.mark.parametrize("name", ["CC BY-NC 4.0", "CC BY-ND 4.0", "", "Unknown"])
def test_reject_restricted_or_unknown_licenses(name):
    with pytest.raises(ValueError, match="licence"):
        verify_license(name)


def catalog(tmp_path, sha1):
    path = tmp_path / "data" / "videos.json"
    path.parent.mkdir()
    path.write_text(json.dumps([{
        "id": "sample", "download_url": "https://upload.wikimedia.org/example.webm",
        "sha1": sha1, "size": 5, "licence": "CC BY 3.0", "extension": ".webm",
    }]))
    return path


def test_fetch_checks_hash_and_records_download(tmp_path, monkeypatch):
    payload = b"video"
    path = catalog(tmp_path, hashlib.sha1(payload).hexdigest())
    monkeypatch.setattr("clip_finder.sources.open_url", lambda url: io.BytesIO(payload))
    result = fetch(path, "sample", tmp_path / "media", delay=0)
    assert result == [tmp_path / "media" / "sample.webm"]
    record = json.loads(path.read_text())[0]["download"]
    assert record["status"] == "verified"
    assert record["sha1"] == hashlib.sha1(payload).hexdigest()
    assert record["completed_at"].endswith("+00:00")


def test_fetch_bad_hash_never_promotes_partial(tmp_path, monkeypatch):
    path = catalog(tmp_path, "0" * 40)
    monkeypatch.setattr("clip_finder.sources.open_url", lambda url: io.BytesIO(b"video"))
    with pytest.raises(ValueError, match="SHA-1"):
        fetch(path, "sample", tmp_path / "media", delay=0)
    assert not (tmp_path / "media" / "sample.webm").exists()
    assert json.loads(path.read_text())[0]["download"]["status"] == "failed"


def test_fetch_refuses_unknown_id(tmp_path):
    path = catalog(tmp_path, "0" * 40)
    with pytest.raises(ValueError, match="Unknown video"):
        fetch(path, "absent", tmp_path / "media", delay=0)


def test_server_retry_after_is_respected(monkeypatch):
    from urllib.error import HTTPError

    from clip_finder.sources import open_url

    calls = []

    def fake_urlopen(*args, **kwargs):
        if not calls:
            calls.append(1)
            raise HTTPError("https://upload.wikimedia.org/test", 429, "slow down",
                            {"Retry-After": "600"}, None)
        return io.BytesIO(b"ok")

    delays = []
    monkeypatch.setattr("clip_finder.sources.urlopen", fake_urlopen)
    monkeypatch.setattr("clip_finder.sources.time.sleep", delays.append)
    with open_url("https://upload.wikimedia.org/test") as response:
        assert response.read() == b"ok"
    assert delays == [600]
