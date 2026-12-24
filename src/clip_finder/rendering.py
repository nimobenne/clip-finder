"""Vertical cuts and ASS captions anchored to the selected word timings."""

import json
import math
import re
import subprocess
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from clip_finder.framing import (
    crop_commands,
    face_centres,
    faceless_shots,
    follow,
    shot_starts,
)
from clip_finder.sources import file_hash, write_json
from clip_finder.transcript import Clip, Word


def run_ffmpeg(arguments: list[str], cwd: Path | None = None) -> None:
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-n", *arguments],
        cwd=cwd, capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise ValueError(f"ffmpeg failed: {result.stderr[-2000:]}")


def probe(video: Path) -> dict[str, Any]:
    result = subprocess.run([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video),
    ], capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"ffprobe failed: {result.stderr[-1000:]}")
    return json.loads(result.stdout)  # type: ignore[no-any-return]


def picture_size(video: Path) -> tuple[int, int]:
    picture = next(s for s in probe(video)["streams"] if s["codec_type"] == "video")
    return int(picture["width"]), int(picture["height"])


def padded_bounds(clip: Clip, words: list[Word], duration: float) -> tuple[float, float]:
    previous = max((w.end for w in words if w.start < clip.start), default=0.0)
    following = min((w.start for w in words if w.start >= clip.end), default=duration)
    # A word starting inside the final selected word cannot be safely separated.
    selected_end = next((i for i, w in enumerate(words) if w.end == clip.end), None)
    if selected_end is not None and selected_end + 1 < len(words):
        following = words[selected_end + 1].start
    if previous > clip.start or following < clip.end:
        raise ValueError("Neighbor word timings overlap this sentence boundary")
    return max(0.0, previous, clip.start - 0.08), min(duration, following, clip.end + 0.08)


def escape_ass(text: str) -> str:
    # Keep transcript text out of ASS override blocks and control escapes.
    return " ".join(text.replace("\\", "").replace("{", "(").replace("}", ")").split())


def ass_time(seconds: float) -> str:
    ticks = max(0, round(seconds * 100))
    hours, remainder = divmod(ticks, 360000)
    minutes, remainder = divmod(remainder, 6000)
    secs, centis = divmod(remainder, 100)
    return f"{hours}:{minutes:02}:{secs:02}.{centis:02}"


def join_pieces(words: list[Word]) -> list[Word]:
    """Whisper splits "$100,000" and "gluten-free" into pieces; caption them as one word."""
    joined: list[Word] = []
    for word in words:
        if joined and re.match(r"%|[,.&-]\w", word.text):
            last = joined[-1]
            joined[-1] = Word(last.start, word.end, last.text + word.text)
        else:
            joined.append(word)
    return joined


def ass_captions(words: list[Word], start: float, end: float) -> str:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,64,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,-1,0,0,0,100,100,0,0,1,4,1,2,100,100,520,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501 - ASS format and style records must occupy one line.
    groups: list[list[Word]] = []
    current: list[Word] = []
    for word in join_pieces([w for w in words if w.start >= start and w.end <= end]):
        if current and (len(current) >= 5
                        or len(" ".join(w.text for w in [*current, word])) > 32
                        or word.start - current[-1].end > 0.45):
            groups.append(current)
            current = []
        current.append(word)
        if word.text.endswith((".", "?", "!")):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    events = []
    for group in groups:
        left, right = group[0].start - start, group[-1].end - start
        if right > left:
            text = escape_ass(" ".join(w.text for w in group))
            events.append(f"Dialogue: 0,{ass_time(left)},{ass_time(right)},Default,,0,0,0,,{text}")
    return header + "\n".join(events) + "\n"


def render(
    video: Path, transcript: dict[str, Any], clips: list[Clip], x_offset: int | None = None,
    output: Path = Path("out"), selection: str = "model",
) -> Path:
    if file_hash(video) != transcript["media_sha1"]:
        raise ValueError("Transcript belongs to different media")
    if not clips or any(not (math.isfinite(c.start) and math.isfinite(c.end)
                            and 20 <= c.end - c.start <= 75) for c in clips):
        raise ValueError("Clips must span 20-75 seconds")
    info = probe(video)
    duration = float(info["format"]["duration"])
    width, height = picture_size(video)
    crop_width = min(width, height * 9 // 16) // 2 * 2
    crop_height = min(height, width * 16 // 9) // 2 * 2
    words = [Word(**word) for word in transcript["words"]]
    bounds = [padded_bounds(clip, words, duration) for clip in clips]
    folder = output / video.stem / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True)
    manifest: dict[str, Any] = {
        "media_sha1": transcript["media_sha1"], "selection": selection,
        "credits": transcript.get("credits"), "clips": [], "x_offset": x_offset,
        "changes": "Sentence excerpt, vertical crop, burned captions and normalized audio.",
    }
    for index, (clip, (start, end)) in enumerate(zip(clips, bounds, strict=True), 1):
        name = f"clip-{index:02}"
        (folder / f"{name}.ass").write_text(ass_captions(words, start, end), encoding="utf-8")
        moves = ""
        slides: list[tuple[float, float]] = []
        if x_offset is None:
            shots = shot_starts(video, start, end - start)
            faces = face_centres(video, start, end - start, (width, height))
            slides = faceless_shots(faces, shots, end - start)
            left, commands = crop_commands(
                follow(faces, shots, crop_width / width), shots, width, crop_width,
            )
            if commands.strip():
                (folder / f"{name}.cmd").write_text(commands, encoding="utf-8")
                moves = f"sendcmd=f={name}.cmd,"
        else:
            left = max(0, min(width - crop_width, (width - crop_width) // 2 + x_offset))
        filters = (
            f"{moves}crop=w={crop_width}:h={crop_height}:x={left}:y=(ih-oh)/2,"
            "scale=1080:1920,setsar=1"
        )
        if slides:
            shown = "+".join(f"gte(t,{a:.3f}-0.005)*lt(t,{b:.3f}-0.005)" for a, b in slides)
            filters = (
                f"split[a][b];[a]{filters}[tall];"
                "[b]scale=1080:-2,pad=1080:1920:0:(oh-ih)/2,setsar=1[whole];"
                f"[tall][whole]overlay=enable='{shown}'"
            )
        filters += f",ass={name}.ass"
        # Seeking in some WebM files drops seconds of sound, so read the audio from the beginning.
        source = str(video.resolve())
        run_ffmpeg([
            "-ss", str(start), "-i", source, "-i", source, "-t", str(end - start),
            "-map", "0:v:0", "-map", "1:a:0", "-vf", filters,
            "-af", f"atrim=start={start},asetpts=PTS-{start}/TB,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "48000",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", f"{name}.mp4",
        ], cwd=folder)
        frames = []
        for label, instant in (("start", 0.2), ("middle", (end - start) / 2),
                               ("end", end - start - 0.2)):
            frame = f"{name}-{label}.png"
            run_ffmpeg([
                "-ss", str(instant), "-i", f"{name}.mp4", "-frames:v", "1", frame,
            ], cwd=folder)
            frames.append(frame)
        manifest["clips"].append({**asdict(clip), "padded_start": start, "padded_end": end,
                                  "file": f"{name}.mp4", "frames": frames})
        write_json(folder / "manifest.json", manifest)
    return folder
