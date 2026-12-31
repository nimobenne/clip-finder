# clip-finder

Turn a talking video into captioned vertical clips. Files stay on disk. There are
no accounts, uploads or posting features.

```mermaid
flowchart LR
    V[Local video] --> W[Whisper word timings]
    W --> S[Numbered sentences]
    S --> P[GPT-6 Luna suggests sentence ranges]
    P --> C[Code checks ranges and budget]
    C --> R[ffmpeg crop and captions]
    S --> N[Random clips, same videos]
    R --> B[Blind test: would you post it?]
    N --> B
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

`fetch all` downloads the fixed 21-video set under `media/`. It checks SHA-1 and
size, waits between downloads, honours server retry instructions, and refuses to
exceed 4 GB. Downloading never changes the catalogue. If a download leaves
a `.part` file, inspect it and remove it before retrying. No media is committed.

## Transcribe

```sh
uv run clip-finder transcribe all
```

Transcription runs one video at a time on CPU with int8 and `small.en`. The first
run downloads the public Whisper model. Use `--whisper-model tiny.en` for a faster,
less accurate pass. Before the first run on a single video, a small multilingual model listens
for a second language and stops with an error if it is sure it hears one. A pass is
remembered in `.cache/english/` until the file changes. `transcribe all` skips this check, so
the fixed set stays as published. Each cache name contains the video hash and Whisper model.
Small word transcripts with their source credits live in `data/transcripts/`.
They retain the video's licence and are not covered by the code's MIT licence.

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
to word times. It keeps up to 5 clips, each 20-50 seconds, without overlap. Clips that
show no face in the first second, or too rarely, are dropped. A picture with five or more
faces counts as audience, not as a face, unless the biggest face is also the highest, like a
speaker standing before seated guests. A bad reply gets one corrective retry. A second
bad reply fails before any new picks or clips are written. All generation attempts save
tokens, estimated dollars, latency and status under `data/runs/`.

`CLIP_FINDER_MODEL` defaults to `gpt-6-luna` and `CLIP_FINDER_EFFORT` to `medium`. The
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

This reproducible render check needs no model API call:

```sh
uv run clip-finder render wozniak --sentences 30 36 --x-offset 220
```

## Results

An editor who runs a short-form channel watched two sets of 20 clips without knowing which
were picked by the model. Each set had 10 model picks and 10 random clips from the same
videos. Random clips also start and end on full sentences and follow the same length limits:
20-75 seconds in test 1 and 20-50 in test 2.
The question was "would you post this?"

| Test | Videos | GPT-6 Luna | Random clips | Chance of a gap this large by luck |
| --- | --- | --- | --- | --- |
| 1. First version | 7 | 6 of 10 | 4 of 10 | 0.33 |
| 2. Improved picker, new videos | 10 | 6 of 10 | 2 of 10 | 0.08 |

**The model looks better than random, but this is not proof.** The last column is Fisher's
exact test, one-sided; 0.05 or lower is the usual bar. It is one person and 20 clips per test.
The model's own score did not rise between the tests. The gap grew because the random clips
did worse on the new videos, so this does not show that the improved picker is better than
the first one.

Unclear votes count as no. Counting them as yes gives 7 against 6 in test 1 and 6 against 3
in test 2.

What broke and what changed:

- **After test 1:** slides were cut off, some clips opened without the speaker, and openings
  and endings were weak. The picker got rules for hooks and endings and a check for a visible
  face, and slides are now shown whole.
- **Before the test 2 vote:** two clips had lost their first 2-3 seconds of sound, because
  seeking in that WebM file skipped audio. Both were rendered again with the same moments.
- **After test 2:** captions sat too low and covered subtitles already in the picture. They
  are now higher. The voted clips had the old position.
  One model pick showed only the audience; the picker now drops clips like that. In one video
  with Spanish speech, the captions skip that part; such videos are now refused.
- **Still open:** one liked model pick needed more context.

Both tests used `gpt-6-luna`. Finding picks cost $0.007 for the seven videos in test 1, at `low`
effort, and $0.021 for the ten in test 2, at `medium`. Answer keys, with the model, effort and
cost per video, are in `data/blind/`, next to the votes and notes.
`uv run python -m evals.blind score --split test2` prints the second result; use `--split test`
for the first.

## Video credits

The fixed split has four development videos, seven videos for test 1 and ten for test 2. Commons API
licence checks, full attribution, durations, source hashes and download URLs live
in [data/videos.json](data/videos.json). `uv run python tools/curate.py` refreshes
that metadata. Each video can be fetched with `uv run clip-finder fetch <ID>`.

| ID | Split | Video | Attribution | Licence |
| --- | --- | --- | --- | --- |
| `wozniak` | dev | [Interview with Steve Wozniak](https://commons.wikimedia.org/wiki/File:Interview_with_Steve_Wozniak.webm) | ConversationEDU | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `nasa-earth` | dev | [NASA Interview Opportunity- Ready for Takeoff - Trailblazing Satellite Will Kick Off New Era Of Earth Observations (SVS14844 - Karen St Germain)](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Ready_for_Takeoff_-_Trailblazing_Satellite_Will_Kick_Off_New_Era_Of_Earth_Observations_(SVS14844_-_Karen_St_Germain).webm) | NASA's Scientific Visualization Studio - eMITS/Michelle Handleman, NASA/GSFC/Angel Kumari, Telophase/Maria-Jose Vinas Garcia, eMITS/Gloriana Wills, ADNET Systems, Inc./Noelia Gonzalez Moreira, ADNET Systems, Inc./Aaron E. Lepsch | [Public domain](https://commons.wikimedia.org/wiki/File:NASA_Interview_Opportunity-_Ready_for_Takeoff_-_Trailblazing_Satellite_Will_Kick_Off_New_Era_Of_Earth_Observations_(SVS14844_-_Karen_St_Germain).webm#Licensing) |
| `space-architect` | dev | [TEDxHouston 2011 - Constance Adams - Space Architect](https://commons.wikimedia.org/wiki/File:TEDxHouston_2011_-_Constance_Adams_-_Space_Architect.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `carthage` | dev | [Paul Ryan Carthage College Commencement Address 2016](https://commons.wikimedia.org/wiki/File:Paul_Ryan_Carthage_College_Commencement_Address_2016.webm) | carthagecollege | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `climate` | test | [Climate change is simple David Roberts at TEDxTheEvergreenStateCollege](https://commons.wikimedia.org/wiki/File:Climate_change_is_simple_David_Roberts_at_TEDxTheEvergreenStateCollege.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `free-software` | test | [Free software, free society Richard Stallman at TEDxGeneva 2014](https://commons.wikimedia.org/wiki/File:Free_software,_free_society_Richard_Stallman_at_TEDxGeneva_2014.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `happiness` | test | [Happiness is all in your mind Gen Kelsang Nyema at TEDxGreenville 2014](https://commons.wikimedia.org/wiki/File:Happiness_is_all_in_your_mind_Gen_Kelsang_Nyema_at_TEDxGreenville_2014.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `cancer-detection` | test | [Jack Andraka - Detecting pancreatic cancer at 15](https://commons.wikimedia.org/wiki/File:Jack_Andraka_-_Detecting_pancreatic_cancer_at_15.webm) | TEDTalentSearch | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `children-divorce` | test | [The impact of divorce on children Tamara D. Afifi at TEDxUCSB](https://commons.wikimedia.org/wiki/File:The_impact_of_divorce_on_children_Tamara_D._Afifi_at_TEDxUCSB.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `music-education` | test | [TEDxSydney - Richard Gill - The Value of Music Education](https://commons.wikimedia.org/wiki/File:TEDxSydney_-_Richard_Gill_-_The_Value_of_Music_Education.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `theatre` | test | [What is theatre capable of Simon Stone at TEDxSydney](https://commons.wikimedia.org/wiki/File:What_is_theatre_capable_of_Simon_Stone_at_TEDxSydney.webm) | TEDx Talks | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `baydoun` | test2 | [.@fordschool - 2017 Commencement - Bilal Baydoun](https://commons.wikimedia.org/wiki/File:.@fordschool_-_2017_Commencement_-_Bilal_Baydoun.webm) | Ford School | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `maher` | test2 | [Bill Maher @ Berkeley 2014 Winter Commencement](https://commons.wikimedia.org/wiki/File:Bill_Maher_@_Berkeley_2014_Winter_Commencement.webm) | UC Berkeley | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `marsalis` | test2 | [Wynton Marsalis' 2013 UVM Commencement Speech](https://commons.wikimedia.org/wiki/File:Wynton_Marsalis%27_2013_UVM_Commencement_Speech.webm) | University of Vermont | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `daniels` | test2 | [President Mitch Daniels’ Spring 2021 Commencement Speech](https://commons.wikimedia.org/wiki/File:President_Mitch_Daniels%E2%80%99_Spring_2021_Commencement_Speech.webm) | Purdue University | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `kannan` | test2 | [UC Berkeley Medalist Radhika Kannan Speaks at Commencement](https://commons.wikimedia.org/wiki/File:UC_Berkeley_Medalist_Radhika_Kannan_Speaks_at_Commencement.webm) | UC Berkeley | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `carter` | test2 | [President Jimmy Carter Interview September 2019](https://commons.wikimedia.org/wiki/File:President_Jimmy_Carter_Interview_September_2019.webm) | Voice of America | [Public domain](https://commons.wikimedia.org/wiki/File:President_Jimmy_Carter_Interview_September_2019.webm#Licensing) |
| `riley` | test2 | [Boots Riley- Resistance and Organizing - Part 1 of 2](https://commons.wikimedia.org/wiki/File:Boots_Riley-_Resistance_and_Organizing_-_Part_1_of_2.webm) | Laura Flanders & Friends | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `space-crew` | test2 | [One-Year Crew Talks About Start of -YearInSpace](https://commons.wikimedia.org/wiki/File:One-Year_Crew_Talks_About_Start_of_-YearInSpace.webm) | NASA Johnson | [Public domain](https://commons.wikimedia.org/wiki/File:One-Year_Crew_Talks_About_Start_of_-YearInSpace.webm#Licensing) |
| `residente` | test2 | [A Conversation with Residente - Bernie Sanders](https://commons.wikimedia.org/wiki/File:A_Conversation_with_Residente_-_Bernie_Sanders.webm) | Bernie 2016 | [CC BY 3.0](https://creativecommons.org/licenses/by/3.0) |
| `butty` | test2 | [VOA'S E2A 60th Anniversary- Reflections from Daybreak Africa Host James Butty](https://commons.wikimedia.org/wiki/File:VOA%27S_E2A_60th_Anniversary-_Reflections_from_Daybreak_Africa_Host_James_Butty.webm) | VOA Africa | [Public domain](https://commons.wikimedia.org/wiki/File:VOA%27S_E2A_60th_Anniversary-_Reflections_from_Daybreak_Africa_Host_James_Butty.webm#Licensing) |

Automatic transcripts are adaptations. Rendered clips also crop, excerpt,
caption and normalise audio. Keep the original credits and licence link with any
shared adaptation. CC BY-SA sources, if added, keep their share-alike terms.

## Limits

- English speech only. A video with a clear stretch of another language is refused. The check
  listens in 15-second windows, so a short phrase can pass and then gets missing or wrong
  captions. It was tried on five videos, one of them bilingual. Whisper can mishear words,
  repeat phrases and place a sentence boundary badly. Captions and punctuation need human review.
- The crop follows a face, which may be someone in the audience instead of the speaker.
  A few listeners filmed up close can pass as a speaker, because fewer than five faces never
  count as audience. So can a crowd whose nearest person is also the highest in the picture.
- A speaker with four or more other faces in view is still dropped when a guest's face is higher
  or looks bigger, or when the speaker is filmed from the side or behind. In the development
  videos, the rule accepted 32 of 36 sampled pictures of a speaker before seated guests and none
  of 63 audience pictures, but only 1 of 92 of a speaker filmed from the side with the audience
  behind. Inspect the saved frames.
- Caption groups follow word timestamps. They are not manually corrected or
  word-by-word animated.
- Loudness uses one ffmpeg normalisation pass, so measured output can differ
  slightly from the target.
- Twenty-one videos are a small, talk-heavy sample. Results do not establish quality on
  podcasts, noisy audio, other languages or unfamiliar topics.
- Licence metadata comes from Commons. This project does not claim ownership of
  videos, transcripts or the people shown.

Code is [MIT licensed](LICENSE), copyright Nimo Benne. Videos and transcripts keep
their own licences.
