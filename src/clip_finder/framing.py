"""Keep the speaker's face inside the vertical crop, shot by shot."""

import re
import subprocess
from importlib.resources import files
from pathlib import Path

SAMPLE_FPS = 4
SAMPLE_WIDTH = 960
DEAD_ZONE = 0.15  # Share of the crop width the face may drift before the crop follows.
SPEED = 0.6  # Largest crop movement per second, in crop widths.
CROWD = 5  # Faces that make an audience, unless a speaker stands out above them.
Faces = list[tuple[float, float, float]]  # Centre x from 0 to 1, area, centre y from 0 to 1.


def shot_starts(video: Path, start: float, duration: float) -> list[float]:
    """Camera cut times, relative to the clip start."""
    result = subprocess.run([
        "ffmpeg", "-hide_banner", "-nostdin", "-ss", str(start), "-i", str(video),
        "-t", str(duration), "-an", "-vf", "scale=320:-2,select='gt(scene,0.25)',showinfo",
        "-f", "null", "-",
    ], capture_output=True, text=True, errors="replace", check=False)
    if result.returncode:
        raise ValueError(f"Shot detection failed: {result.stderr[-1000:]}")
    cuts = [float(t) for t in re.findall(r"pts_time:([\d.]+)", result.stderr)]
    return [0.0, *(t for t in cuts if t > 0)]


def face_centres(
    video: Path, start: float, duration: float, size: tuple[int, int],
) -> list[Faces]:
    """Every face in each sample."""
    import cv2
    import numpy as np

    width = SAMPLE_WIDTH
    height = round(size[1] * width / size[0] / 2) * 2
    model = files("clip_finder") / "models" / "face_detection_yunet_2023mar.onnx"
    detector = cv2.FaceDetectorYN.create(str(model), "", (width, height), 0.7)
    samples: list[Faces] = []
    with subprocess.Popen([
        "ffmpeg", "-loglevel", "error", "-nostdin", "-ss", str(start), "-i", str(video),
        "-t", str(duration), "-an", "-vf", f"fps={SAMPLE_FPS},scale={width}:{height}",
        "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
    ], stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        while len(raw := process.stdout.read(width * height * 3)) == width * height * 3:
            image = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            _, faces = detector.detect(image)
            samples.append([(float((f[0] + f[2] / 2) / width), float(f[2] * f[3]),
                             float((f[1] + f[3] / 2) / height))
                            for f in (faces if faces is not None else [])])
    if process.returncode:
        raise ValueError("Reading frames for face detection failed")
    return samples


def shows_speaker(faces: Faces) -> bool:
    if len(faces) < CROWD:
        return bool(faces)
    # A speaker standing before seated guests has the biggest face and the highest one. In an
    # audience the biggest faces are the nearest, at the bottom.
    return max(faces, key=lambda f: f[1]) == min(faces, key=lambda f: f[2])


def visual_problem(
    video: Path, start: float, duration: float, size: tuple[int, int],
) -> str | None:
    """Why this stretch would look weak, or None. The picker itself only reads words."""
    speaker = [shows_speaker(faces) for faces in face_centres(video, start, duration, size)]
    if sum(speaker[:SAMPLE_FPS]) < SAMPLE_FPS / 2:
        return "no face, or only a crowd, in the first second"
    share = sum(speaker) / len(speaker)
    return None if share >= 0.6 else f"a face, not a crowd, is visible only {share:.0%} of the time"


def faceless_shots(
    samples: list[Faces], shots: list[float], duration: float,
) -> list[tuple[float, float]]:
    """Shots with almost no face, such as slides: shown whole instead of cropped."""
    spans = []
    for start, end in zip(shots, [*shots[1:], duration], strict=True):
        rows = [faces for i, faces in enumerate(samples) if start <= i / SAMPLE_FPS < end]
        if rows and sum(bool(faces) for faces in rows) < 0.2 * len(rows):
            spans.append((start, end))
    return spans


def follow(
    samples: list[Faces], shots: list[float], crop: float,
) -> list[tuple[float, float]]:
    """Crop centres as (time, x). `crop` is the crop width as a share of the frame width."""
    path: list[tuple[float, float]] = []
    for index, shot in enumerate(shots):
        end = shots[index + 1] if index + 1 < len(shots) else float("inf")
        rows = [(i / SAMPLE_FPS, faces) for i, faces in enumerate(samples)
                if shot <= i / SAMPLE_FPS < end]
        found: list[tuple[float, float]] = []
        for time, faces in rows:
            if faces:
                # Stay with the same person; start each shot on the largest face.
                x = (max(faces, key=lambda f: f[1])[0] if not found
                     else min(faces, key=lambda f: abs(f[0] - found[-1][1]))[0])
                if not found or abs(x - found[-1][1]) < crop:
                    found.append((time, x))
        # Too few sightings are usually a slide or an audience shot.
        if not found or len(found) < 0.2 * len(rows):
            path.append((shot, 0.5))
            continue
        opening = sorted(x for _, x in found[:3])
        centre = opening[len(opening) // 2]
        path.append((shot, centre))
        for position in range(1, len(found)):
            time = found[position][0]
            near = sorted(x for _, x in found[max(0, position - 1):position + 2])
            drift = near[len(near) // 2] - centre
            if abs(drift) > DEAD_ZONE * crop:
                step = SPEED * crop / SAMPLE_FPS
                centre += max(-step, min(step, drift))
            path.append((time, centre))
    return path


def crop_commands(
    path: list[tuple[float, float]], shots: list[float], width: int, crop_width: int,
    fps: float = 30,
) -> tuple[int, str]:
    """First x, and ffmpeg sendcmd lines that glide within a shot and jump at a cut."""
    def pixel(centre: float) -> int:
        return max(0, min(width - crop_width, round(centre * width - crop_width / 2)))

    lines = []
    for (time, x), (next_time, next_x) in zip(path, path[1:], strict=False):
        if next_time in shots:
            # Land just before the new shot's first frame.
            lines.append(f"{max(0, next_time - 0.005):.3f} crop x {pixel(next_x)};")
            continue
        steps = max(1, round((next_time - time) * fps)) if pixel(x) != pixel(next_x) else 0
        for step in range(1, steps + 1):
            share = step / steps
            lines.append(f"{time + (next_time - time) * share:.3f} crop x "
                         f"{pixel(x + (next_x - x) * share)};")
    return pixel(path[0][1]), "\n".join(lines) + "\n"
