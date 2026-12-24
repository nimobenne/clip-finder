# clip-finder

Takes a long talking video, finds the best moments and makes captioned vertical clips. Portfolio project. Plan: `mdfiles/plan.md`. Work is tracked as GitHub issues in `nimobenne/clip-finder`.

## Rules

- Private until the publish issue is done. Issues and commits become public with the repo, so write them for outside readers.
- Fresh code only. Copy nothing from another project unless its origin and licence are confirmed.
- Test and demo videos must be public domain or allow edits and reuse. Record source and licence for each.
- No accounts, uploads or posting. Output is files on disk.
- Large media stays out of git.

## Check and vital flows

Run `uv run check` for Ruff, mypy and pytest. The checks need no API key or model download.
Proposed vital flows, waiting for Nimo's approval:

1. One command turns the sample video into captioned clips.
2. Clips start and end on full sentences.
3. Captions match the speech timing.
4. A bad model reply fails with a clear message and writes no clip.

## Next up

1. #6: demo video, fresh-clone test, secrets scan. The owner approves before the repo goes public.
2. #12: videos with two languages. The caption position part is done.
3. #13: tell the speaker apart from the audience. Tune on the development videos only.

Both blind tests are finished; results are in the README. Do not reuse their videos for tuning.
