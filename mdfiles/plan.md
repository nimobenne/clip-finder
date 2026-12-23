# Plan: clip finder

Goal: test whether a model can pick clip moments as well as an experienced editor, in a tool that makes the clips too.

## How it works

Video -> transcript with word timings -> model suggests moments with reasons -> code checks the times and sentence ends -> ffmpeg cuts to 9:16 and adds captions.

## Steps

Status lives in the GitHub issues. Do them in this order.

1. Test set: 10 reusable videos, with the best moments marked by hand before any model output is seen.
2. Transcript and moment picking.
3. Vertical cut and captions.
4. Score picks against the hand-marked moments and two simple baselines.
5. README, demo video and publish.

## Choices

- Python, faster-whisper on the local machine, a model API for picking moments, ffmpeg for video.
- Try transcript only first. Add video frames only if the test shows they help.
- Centre crop first. Face tracking only if the sample clips need it.
- Command line only. No web app.

## Done

One command makes clips from the sample video, one command prints the scores, and the README shows both with failures included.
