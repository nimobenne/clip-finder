# Blind test

Reads the catalogue, transcripts, saved picks and local videos. `python -m evals.blind build`
mixes the best model pick with one random clip per test video, renders them in random order and
writes `data/blind/<split>/key.json`, with the model, effort and cost of each video's picks from
`data/runs/`; a value the run record does not hold is saved as `unknown`. The key also lists
every run on the split's videos, including failed, repeated and no-clip runs, with no total. It refuses to replace an existing key. Do not show the key to the person voting.

Votes go in `data/blind/<split>/votes.json` (clip number to true or false). `python -m evals.blind
score` stops unless every clip has one vote. `uv run check` tests the selection and scoring.
