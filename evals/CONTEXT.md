# Offline evaluation

Read the fixed test split in `data/videos.json`, word transcripts, real picks and
usage records, owner-exported marks, and local video audio. Match picks to marks
one to one at temporal IoU >= 0.5. Compare against 200 fixed-seed random draws and
loudest sentence-aligned windows, with the same clip count as the real picks.

`clip-finder eval` prints and writes the result to `out/evaluation.json`. It stops
before scoring if marks are missing or invalid. `uv run check` tests matching and
both baselines without videos, keys or model downloads.
