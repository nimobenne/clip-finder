import argparse
from pathlib import Path

from clip_finder.sources import fetch


def main() -> None:
    parser = argparse.ArgumentParser(description="Download reusable test videos locally.")
    parser.add_argument("command", choices=["fetch"])
    parser.add_argument("video", nargs="?", default="all")
    args = parser.parse_args()
    try:
        fetch(Path("data/videos.json"), args.video, Path("media"))
    except (ValueError, OSError) as error:
        parser.exit(1, f"Error: {error}\n")
