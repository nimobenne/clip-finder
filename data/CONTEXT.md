# Video and annotation data

`tools/curate.py` reads the Commons API and writes `videos.json` with verified licences,
hashes, attribution and the fixed 3 dev / 7 test split. `clip-finder fetch` reads this
catalogue, downloads to `media/` and records each download in the catalogue.

Transcription writes word timings under `transcripts/`. Hand marking writes to
`marks/` only when the owner exports and saves marks. Picking writes to `picks/`
and records usage under `runs/`. Marks and picks stay out of git.

Stop if a licence is unsupported, a download hash differs, or the media limit is
exceeded. `uv run check` checks the code; downloading checks each file hash.
