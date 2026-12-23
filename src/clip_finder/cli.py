import argparse
from pathlib import Path

from clip_finder.picking import pick
from clip_finder.sources import fetch, read_json
from clip_finder.transcript import sentences_from, transcribe


def video_path(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path
    for video in read_json(Path("data/videos.json")):
        if video["id"] == value:
            path = Path("media") / str(video["id"] + video["extension"])
            if not path.is_file():
                raise ValueError(f"Missing {path}; run clip-finder fetch {value}")
            return path
    raise ValueError(f"Video not found: {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Make sentence-aligned captioned clips locally.")
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch", help="Download a licensed video by ID, or all")
    download.add_argument("video", nargs="?", default="all")
    for name in ("transcribe", "pick"):
        command = sub.add_parser(name)
        command.add_argument("video", help="Path or catalogue ID; transcribe also accepts all")
        command.add_argument("--whisper-model", default="small.en")
        if name == "pick":
            command.add_argument("--dollar-cap", type=float, default=0.05)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch(Path("data/videos.json"), args.video, Path("media"))
            return
        values = ([v["id"] for v in read_json(Path("data/videos.json"))]
                  if args.command == "transcribe" and args.video == "all" else [args.video])
        for value in values:
            path = video_path(value)
            transcript_path = transcribe(path, args.whisper_model)
            print(f"Transcript: {transcript_path}", flush=True)
            if args.command == "pick":
                transcript = read_json(transcript_path)
                result = pick(
                    sentences_from(transcript), transcript["media_sha1"], cap=args.dollar_cap,
                )
                print(f"Saved {len(result['clips'])} picks; run {result['run_id']}")
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
