import argparse
from pathlib import Path

from openai import OpenAIError

from clip_finder.framing import visual_problem
from clip_finder.picking import pick, validate_saved_picks
from clip_finder.rendering import picture_size, render
from clip_finder.sources import fetch, read_json
from clip_finder.transcript import Clip, check_english, sentences_from, transcribe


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
    for name in ("transcribe", "pick", "render", "make"):
        command = sub.add_parser(name)
        command.add_argument("video", help="Path or catalogue ID; transcribe also accepts all")
        command.add_argument("--whisper-model", default="small.en")
        if name in ("pick", "make"):
            command.add_argument("--dollar-cap", type=float, default=0.05)
        if name in ("render", "make"):
            command.add_argument(
                "--x-offset", type=int,
                help="Fixed crop, in source pixels from centre; default follows faces",
            )
        if name == "render":
            command.add_argument("--sentences", nargs=2, type=int, metavar=("START", "END"),
                                 help="A manual render check")
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch(Path("data/videos.json"), args.video, Path("media"))
            return
        values = ([v["id"] for v in read_json(Path("data/videos.json"))]
                  if args.command == "transcribe" and args.video == "all" else [args.video])
        for value in values:
            path = video_path(value)
            # "all" is the fixed test set, kept as published. It includes one bilingual video.
            if args.video != "all":
                check_english(path)
            transcript_path = transcribe(path, args.whisper_model)
            print(f"Transcript: {transcript_path}", flush=True)
            transcript = read_json(transcript_path)
            sentences = sentences_from(transcript)
            if args.command in ("pick", "make"):
                result = pick(
                    sentences, transcript["media_sha1"], cap=args.dollar_cap,
                    look=lambda c, path=path: visual_problem(  # type: ignore[misc]
                        path, c.start, c.end - c.start, picture_size(path)),
                )
                print(f"Saved {len(result['clips'])} picks; run {result['run_id']}")
            if args.command in ("render", "make"):
                selection = "model"
                if args.command == "render" and args.sentences:
                    start, end = args.sentences
                    if not 1 <= start <= end <= len(sentences):
                        raise ValueError("Manual sentence range is out of bounds")
                    clips = [Clip(
                        start, end, sentences[start - 1].start, sentences[end - 1].end,
                        "Hand-chosen render check", "Manual range for visual verification",
                    )]
                    selection = "manual-render-check"
                else:
                    stored = read_json(Path("data/picks") / f"{transcript['media_sha1']}.json")
                    clips = validate_saved_picks(stored, sentences, transcript["media_sha1"])
                folder = render(path, transcript, clips, args.x_offset, selection=selection)
                print(f"Rendered: {folder}")
    except (ValueError, OSError, OpenAIError) as error:
        parser.exit(1, f"Error: {error}\n")
