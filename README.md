# clip-finder

Turn a talking video into captioned vertical clips. Files stay on disk. There are
no accounts, uploads or posting features. The repository stays private until the
owner approves publishing.

```mermaid
flowchart LR
    V[Local video] --> W[Whisper word timings]
    W --> S[Numbered sentences]
    S --> P[GPT-6 Luna suggests sentence ranges]
    P --> C[Code checks ranges and budget]
    C --> R[ffmpeg crop and captions]
    S --> M[Owner marks moments before seeing picks]
    M --> E[Offline evaluation]
    C --> E
```

## Setup

Install Python 3.12, [uv](https://docs.astral.sh/uv/) and an ffmpeg build with
libass, libx264, ffprobe and an Arial-compatible font. Run commands from this
repository's root. Windows and Linux are supported by the code; local media checks
use Windows.

```sh
uv sync --locked
uv run check
uv run clip-finder --help
uv run clip-finder fetch wozniak
```

`fetch all` downloads the fixed ten-video set under `media/`. It checks SHA-1 and
size, waits between downloads, honours server retry instructions, and refuses to
exceed 4 GB. The catalogue records download times and hashes. If a download leaves
a `.part` file, inspect it and remove it before retrying. No media is committed.

## Transcribe and mark first

```sh
uv run clip-finder transcribe all
uv run clip-finder mark wozniak
```

Transcription runs one video at a time on CPU with int8 and `small.en`. The first
run downloads the public Whisper model. Use `--whisper-model tiny.en` for a faster,
less accurate pass. Each cache name contains the video hash and Whisper model.
Small word transcripts with their source credits live in `data/transcripts/`.
They retain the video's licence and are not covered by the code's MIT licence.

`mark` writes `out/marks/<video>.html`. Open it locally in a browser. Click a
sentence, set the start, click the last sentence and set the end. Add a reason and
save the moment. Export when finished. Move the downloaded JSON file into
`data/marks/<video>.json`. Refreshing the page clears unsaved marks.

Mark all seven test videos before making or opening their automated picks. The
marking page contains no picks. Only the owner creates these annotations.

## Pick and render

Provide `OPENAI_API_KEY` in your shell environment for picking. Do not put a key
in the repository. The CLI does not load `.env` files.

```sh
uv run clip-finder make wozniak --dollar-cap 0.05
```

Individual stages also work:

```sh
uv run clip-finder transcribe wozniak
uv run clip-finder pick wozniak --dollar-cap 0.05
uv run clip-finder render wozniak
```

Paths such as `media/wozniak.webm` work anywhere a video ID is accepted. Each pick
contains a title, reason and start/end sentence numbers. Code maps those numbers
to word times. It requires 3-5 clips, each 20-75 seconds, without overlap. A bad
reply gets one corrective retry. A second bad reply fails before any new picks
or clips are written. All generation attempts save tokens, estimated dollars,
latency and status under `data/runs/`.

`CLIP_FINDER_MODEL` defaults to `gpt-6-luna` and `CLIP_FINDER_EFFORT` to `low`. The
known rate is $0.10 per million input tokens and $0.50 per million output tokens,
including reasoning, for prompts up to 272,000 tokens. Before each request the CLI
reserves the highest possible cost, counting every byte as a token. It refuses
unknown model prices, longer prompts and requests that cannot fit the remaining
run cap. SDK generation retries are disabled. See the official
[pricing](https://developers.openai.com/api/docs/models/gpt-6-luna) and
[structured output](https://developers.openai.com/api/docs/guides/structured-outputs)
documentation. Review the pinned price before changing models.

Renders go into a separate folder under `out/<video>/` for each run. Each folder
contains MP4 clips, ASS captions, a credit manifest and start/middle/end PNGs.
Output is 1080×1920, H.264/AAC, with square pixels, short caption groups and
loudness normalisation near -16 LUFS. Padding is at most 80 ms and stops at the
neighboring word. The crop
follows the speaker's face within each shot and jumps at camera cuts. Shots without a
face, such as slides, use the centre. `--x-offset` fixes the crop instead, in source
pixels from the centre; positive moves right.

This reproducible render check needs no model API call and creates no owner marks:

```sh
uv run clip-finder render wozniak --sentences 30 36 --x-offset 220
```

## Evaluate

After the owner saves all test marks, run `pick` on each test video, then:

```sh
uv run clip-finder eval
```

Evaluation refuses missing marks. It uses maximum one-to-one matching at temporal
intersection over union of at least 0.5. It prints JSON and saves
`out/evaluation.json`: recall, precision, each missed mark, dollars and elapsed
time. It compares the real picks with 200 fixed-seed random draws and loudest
valid windows, using the same clip count and sentence boundaries. Random misses
include the fraction of draws that miss each mark. Shared transcription time is
reported separately. Dollars cover the model API, not local electricity or hardware.

| Method | Recall | Precision | Cost | Time |
| --- | --- | --- | --- | --- |
| GPT-6 Luna | Pending owner marks and API run | Pending | Pending | Pending |
| Random valid windows | Pending same marks | Pending | $0 API | Pending |
| Loudest valid windows | Pending same marks | Pending | $0 API | Pending |

No model picks or scores are fabricated. Unit tests use explicitly named fake
replies. API selection quality and end-to-end `make` remain unverified without an
API run. The demo, publication approval and public CI run remain pending.

## Video credits

The fixed split has three development videos and seven test videos. Commons API
licence checks, full attribution, durations, source hashes and download URLs live
in [data/videos.json](data/videos.json). `uv run python tools/curate.py` refreshes
that metadata. Each video can be fetched with `uv run clip-finder fetch <ID>`.

| ID | Split | Video | Attribution | Licence |
| --- | --- | --- | --- | --- |
| `wozniak` | dev | [Interview with Steve Wozniak](https://commons.wikimedia.org/wiki/File:Interview_with_Steve_Wozniak.webm) | ConversationEDU | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `nasa-earth` | dev | [NASA Interview Opportunity- Ready for Takeoff - Trailblazing Satellite Will Kick Off New Era Of Earth Observations (SVS14844 - Karen St Germain)](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Ready_for_Takeoff_-_Trailblazing_Satellite_Will_Kick_Off_New_Era_Of_Earth_Observations_(SVS14844_-_Karen_St_Germain).webm) | NASA's Scientific Visualization Studio - eMITS/Michelle Handleman, NASA/GSFC/Angel Kumari, Telophase/Maria-Jose Vinas Garcia, eMITS/Gloriana Wills, ADNET Systems, Inc./Noelia Gonzalez Moreira, ADNET Systems, Inc./Aaron E. Lepsch | [Public domain](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Ready_for_Takeoff_-_Trailblazing_Satellite_Will_Kick_Off_New_Era_Of_Earth_Observations_(SVS14844_-_Karen_St_Germain).webm#Licensing) |
| `space-architect` | dev | [TEDxHouston 2011 - Constance Adams - Space Architect](https://commons.wikimedia.org/wiki/File:TEDxHouston_2011_-_Constance_Adams_-_Space_Architect.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `climate` | test | [Climate change is simple David Roberts at TEDxTheEvergreenStateCollege](https://commons.wikimedia.org/wiki/File:Climate_change_is_simple_David_Roberts_at_TEDxTheEvergreenStateCollege.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `free-software` | test | [Free software, free society Richard Stallman at TEDxGeneva 2014](https://commons.wikimedia.org/wiki/File:Free_software,_free_society_Richard_Stallman_at_TEDxGeneva_2014.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `happiness` | test | [Happiness is all in your mind Gen Kelsang Nyema at TEDxGreenville 2014](https://commons.wikimedia.org/wiki/File:Happiness_is_all_in_your_mind_Gen_Kelsang_Nyema_at_TEDxGreenville_2014.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `cancer-detection` | test | [Jack Andraka - Detecting pancreatic cancer at 15](https://commons.wikimedia.org/wiki/File:Jack_Andraka_-_Detecting_pancreatic_cancer_at_15.webm) | TEDTalentSearch | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `children-divorce` | test | [The impact of divorce on children Tamara D. Afifi at TEDxUCSB](https://commons.wikimedia.org/wiki/File:The_impact_of_divorce_on_children_Tamara_D._Afifi_at_TEDxUCSB.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `music-education` | test | [TEDxSydney - Richard Gill - The Value of Music Education](https://commons.wikimedia.org/wiki/File:TEDxSydney_-_Richard_Gill_-_The_Value_of_Music_Education.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `theatre` | test | [What is theatre capable of Simon Stone at TEDxSydney](https://commons.wikimedia.org/wiki/File:What_is_theatre_capable_of_Simon_Stone_at_TEDxSydney.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |

Automatic transcripts are adaptations. Rendered clips also crop, excerpt,
caption and normalise audio. Keep the original credits and licence link with any
shared adaptation. CC BY-SA sources, if added, keep their share-alike terms.

## Limits

- English speech only. Whisper can mishear words, repeat phrases and place a
  sentence boundary badly. Captions and punctuation need human review.
- Centre crop can miss a speaker in a wide shot. A fixed offset helps one
  framing, but cannot follow people or camera changes. Inspect the saved frames.
- Caption groups follow word timestamps. They are not manually corrected or
  word-by-word animated.
- Loudness uses one ffmpeg normalisation pass, so measured output can differ
  slightly from the target.
- Ten videos are a small, talk-heavy sample. Results do not establish quality on
  podcasts, noisy audio, other languages or unfamiliar topics.
- Licence metadata comes from Commons. This project does not claim ownership of
  videos, transcripts or the people shown.

Code is [MIT licensed](LICENSE), copyright Nimo Benne. Videos and transcripts keep
their own licences.
