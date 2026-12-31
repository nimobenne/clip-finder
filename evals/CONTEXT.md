# Blind test

Reads the catalogue, transcripts, saved picks and local videos. `python -m evals.blind build`
mixes the best model pick with one random clip per test video, renders them in random order and
writes `data/blind/<split>/key.json`, with the model, effort and cost of each video's picks from
`data/runs/`; a value the run record does not hold is saved as `unknown`. The key also lists
every run on the split's videos, including failed, repeated and no-clip runs, with no total. It refuses to replace an existing key. Do not show the key to the person voting.

`build --against rules` uses a rule-based clip in place of the random one: a number, "you" or a
strong word in the first sentence, no weak opening, about 35 seconds, and the same picture check as
the model's picks. The rules were fixed before any vote. The clip may overlap the model's pick.

`python -m evals.blind page` writes `out/blind/<split>/index.html` beside renamed copies of the
clips. It works on a phone, keeps votes in the browser and saves them as a file. It shows nothing
from the key. To open it on a phone, run `python -m http.server --directory out/blind/<split>` and
use this computer's address on the same Wi-Fi.

Each voter's file goes in `data/blind/<split>/`, named `votes.json`, `votes-2.json` and so on (clip
number to true or false), without the voter's name. `python -m evals.blind score` prints every voter,
the majority per clip and the chance of the gap by luck. It stops if a voter missed a clip or the
number of voters is even. `uv run check` tests the selection and scoring.
