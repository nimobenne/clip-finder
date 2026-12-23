"""Licensed Commons sources and polite, hash-checked local downloads."""

import hashlib
import json
import re
import time
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, BinaryIO, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

USER_AGENT = "ClipFinder/0.1 (local reusable speech video research; no automated uploads)"
MAX_MEDIA_BYTES = 4_000_000_000


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha1").hexdigest()


def verify_license(name: str) -> None:
    if not re.fullmatch(r"Public domain|CC0(?: 1\.0)?|CC BY(?:-SA)? [1-4]\.0", name):
        raise ValueError(f"Unsupported or unknown licence: {name!r}")


def open_url(url: str) -> BinaryIO:
    if not url.startswith(("https://upload.wikimedia.org/", "https://commons.wikimedia.org/")):
        raise ValueError("Downloads must come from Wikimedia Commons")
    for attempt in range(4):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            return cast(BinaryIO, urlopen(request, timeout=90))
        except HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == 3:
                raise
            retry = error.headers.get("Retry-After", "5")
            try:
                delay = float(retry)
            except ValueError:
                delay = (parsedate_to_datetime(retry) - datetime.now(UTC)).total_seconds()
            delay = max(5 * (attempt + 1), delay)
            print(f"Wikimedia HTTP {error.code}; waiting {delay:g} seconds", flush=True)
            time.sleep(delay)
    raise RuntimeError("Download retries exhausted")


def fetch(catalog: Path, video_id: str, media: Path, delay: float = 10) -> list[Path]:
    videos = read_json(catalog)
    selected = [v for v in videos if video_id == "all" or v["id"] == video_id]
    if not selected:
        raise ValueError(f"Unknown video: {video_id}")
    media.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, video in enumerate(selected):
        verify_license(video["licence"])
        if not re.fullmatch(r"[a-z0-9-]+", video["id"]):
            raise ValueError("Invalid video ID")
        target = media / (video["id"] + video["extension"])
        if target.exists():
            if file_hash(target) != video["sha1"]:
                raise ValueError(f"SHA-1 mismatch: {target}; keep or remove it manually")
            paths.append(target)
            continue
        partial = target.with_suffix(target.suffix + ".part")
        if partial.exists():
            raise ValueError(f"Partial exists: {partial}; inspect and remove it before retrying")
        used = sum(p.stat().st_size for p in media.rglob("*") if p.is_file())
        if used + video["size"] > MAX_MEDIA_BYTES:
            raise ValueError("Media would exceed the 4 GB limit")
        if index:
            time.sleep(delay)
        video["download"] = {
            "status": "started", "started_at": datetime.now(UTC).isoformat(),
            "path": str(target), "url": video["download_url"],
        }
        write_json(catalog, videos)
        try:
            with open_url(video["download_url"]) as response, partial.open("xb") as output:
                downloaded = 0
                while chunk := response.read(1024 * 1024):
                    downloaded += len(chunk)
                    if downloaded > video["size"] or used + downloaded > MAX_MEDIA_BYTES:
                        raise ValueError("Download exceeds its recorded size or the 4 GB limit")
                    output.write(chunk)
            actual = file_hash(partial)
            if actual != video["sha1"] or downloaded != video["size"]:
                raise ValueError(f"SHA-1 or size mismatch: {video['id']}")
            partial.replace(target)
            video["download"].update(
                status="verified", completed_at=datetime.now(UTC).isoformat(),
                sha1=actual, bytes=downloaded,
            )
        except Exception as error:
            video["download"].update(
                status="failed", completed_at=datetime.now(UTC).isoformat(), error=str(error),
            )
            raise
        finally:
            write_json(catalog, videos)
        paths.append(target)
        print(f"Verified {target} ({video['size']:,} bytes)", flush=True)
    return paths
