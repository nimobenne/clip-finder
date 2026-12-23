# Blind test

Reads the catalogue, transcripts, saved picks and local videos. `python -m evals.blind build`
mixes model picks with random clips from the test videos, renders them in random order and
writes `data/blind/key.json`. It refuses to replace an existing key. Do not show the key to
the person voting.

Votes go in `data/blind/votes.json` (clip number to true or false). `python -m evals.blind
score` stops unless every clip has one vote. `uv run check` tests the selection and scoring.
