# alpr-edge-cv

Reads license plates from gate video and logs each vehicle once, with the time and direction. Everything happens on your own computer.

![Two lanes of cars with their plates marked and read](assets/demo.gif)

*Real car photos carrying invented plate numbers. Green is verified, orange needs a person to check.*

> **This is a demonstration, not a system to bill or ticket from.** On its own test it reads about 79% of good-sized plates correctly, short of the 92% it aimed for. A person should check any read before acting on it. Many places also have laws about recording plates: check yours first.

## In plain terms

Imagine a guard at a gate writing down the license plate of every car that passes, with the time and whether it was
coming or going. This tool does that from a video of the gate, and tells you which plates to double-check.

1. **It looks for plates.** A video is a fast series of still pictures. The tool searches each one for anything that
   looks like a license plate.
2. **It reads each plate many times.** One picture can be blurred, dim or full of glare, so the tool reads the same
   plate in picture after picture as the car moves.
3. **It takes a vote.** Say most readings have an 8 in the third spot and a few have a B. The 8 usually wins, and
   clearer readings count for more. This works much like asking several people to read a smudged sign and going with
   what most of them saw.
4. **It writes one line per car.** You mark where the gate is in the picture. When a car crosses that line, the tool
   logs its plate, the time and the direction. Signs and parked cars are left out because they don't move.
5. **It asks for help.** If the readings disagree, the plate is too small, or a shape could be either an O or a Q, the
   tool marks that plate for a person to check, and can show you pictures of it.

It does make mistakes. In its own test, it got about 4 in 5 good-sized plates exactly right, and 2 of the 34 plates it
was confident about were wrong. So treat the log as a helpful first draft, and check a plate yourself before acting on it.

The video is read on your own computer and isn't sent anywhere. The tool reads plates only: it doesn't look up who owns
a car. A plate can still point to a person, though, so treat the log as private.

## Quick start

You need [uv](https://docs.astral.sh/uv/). The models are included, so nothing is downloaded when it runs.

```bash
make run
```

That reads the demo clip and writes `assets/sample_gate_log.csv`. For your own video:

```bash
uv run python alpr.py gate.mp4 --in right --format AAA9999 --start 2026-12-23T08:00
```

| Option | Default | What it does |
| --- | --- | --- |
| `--in` | `right` | Which way vehicles move across the picture when they enter |
| `--line` | `0.5` | Where the gate is, from 0 to 1 across the picture |
| `--format` | any 4 to 8 characters | A plate layout to expect: `A` for a letter, `9` for a digit. Repeat it for more than one |
| `--start` | none | When the recording began, to log real times instead of seconds |
| `--out` | `<video>_log.csv` | Where to save the log, `.csv` or `.json` |
| `--hash-key` | off | Log scrambled plates, using the secret in this file |
| `--review-crops` | off | Save a picture of each plate that needs review to this folder |
| `--preview` | off | Save a copy of the video with the plates marked |

**Use `--format` if you can.** It settles whether a shape is a letter or a digit, such as `O` or `0`.

### Review page

```bash
make review
```

This opens a page at `http://127.0.0.1:8765` that only your computer can reach. Drop in a video, drag the line to the gate, then check each doubtful plate beside its pictures: correct it if needed and press Enter. **Download the log before you close it.** The video copy, pictures and corrections are deleted when you press Ctrl+C.

Plates a person has checked are marked `CHECKED`, and a corrected one keeps the original read in the reason column. The page lists doubtful plates first, but `VERIFIED` reads can be wrong too, so look through **All** when it matters.

### The log

One row per vehicle: time, direction (`IN` or `OUT`), plate, confidence, number of reads, and `VERIFIED` or `NEEDS_REVIEW` with the reason. A plate goes to review when it has fewer than 3 reads, the reads disagree, it is under 80 pixels wide, it doesn't fit the format, it never crossed the line, or it contains shapes nobody could tell apart (`O` and `Q`, and without a format also `0`, `1` and `I`).

## How it works

1. **Find** the plates in every frame, with a YOLOv9 model from [open-image-models](https://github.com/ankandrew/open-image-models).
2. **Read** each one, with a plate-reading model from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr).
3. **Follow** each plate from frame to frame, including behind a post. Signs and parked cars are ignored because they don't move.
4. **Vote**, character by character, across all the reads of one vehicle.
5. **Log** it once, when it crosses the line.

## Results

From `make eval`: 60 vehicles in a generated clip, with motion blur, glare, dim light, mud, and a post hiding the plates just as they cross the line. The settings were chosen on a different clip, and this one was scored once.

| Setup | All plates | Plates 80+ pixels wide | Marked verified | Verified but wrong |
| --- | --- | --- | --- | --- |
| One frame, no voting | 23/60 (38%) | 22/48 (46%) | – | – |
| Voting across frames | 39/60 (65%) | 36/48 (75%) | 10 | 0 |
| Voting and `--format` | 42/60 (70%) | 38/48 (79%) | 34 | **2** |

| Goal | Target | Measured |
| --- | --- | --- |
| Vehicles found | 95% | 100% (60 of 60) |
| Vehicles logged twice | 0 | 0 |
| Plates read exactly, 80+ pixels wide | 92% | **79%, missed** |
| Characters wrong, all plates | 3% or less | **13.1%, missed** |
| Speed at 1920×1080, Apple M5 Pro | 20 frames a second | 52 |
| One frame on its own, 95th percentile | 50 ms | **about 60 ms, missed** |
| Memory | under 2 GB | 1.4 GB |

**About these numbers:**

- **`VERIFIED` does not mean certain.** 2 of 34 were wrong here, and so is one in the demo clip (`8VWI462`, logged as `BVI1462`).
- Earlier versions scored 74% and 69% on two other 60-vehicle clips, so expect several points of luck either way.
- The clip is hard in ways real plates often aren't: it uses `I`, `O` and `Q` as freely as other letters, and many places avoid them.
- It is easy in other ways: seven car photos, sliding sideways, one plate style. Real footage could score higher or lower, and hasn't been tested.

### Tried and dropped

Measured on a separate 40-vehicle practice clip:

| Idea | Outcome |
| --- | --- |
| Apple Vision as the reader | 21% of single frames read exactly, against 46% for the plate reader on the same crops |
| Undoing the camera angle before reading | 25 of 31 plates, the same as a plain crop with a 10% margin |
| Blending several frames into one | 18 or 19 of 31, worse |

## Privacy

- Nothing is sent anywhere. A test runs the tool with the network blocked (macOS only).
- The command saves no pictures unless you ask for them. The review page keeps its copies in a temporary folder until you stop it.
- `--hash-key` replaces each plate with a keyed hash, so you can count repeat visits without storing plates. Make a secret with `openssl rand -hex 32 > gate.key`. **This is pseudonymous, not anonymous:** anyone with the secret can test a plate against the log, and a misread plate gets a different hash. A plain SHA-256 would be no protection, because there are few enough plates to try them all.

## Not included

Live cameras, gate control, billing, watchlists, and stacked two-line or non-Latin plates.

## Development

```bash
make test   # logic, plus blank, noisy and damaged video, and the review page
make eval   # the results above; needs ffmpeg
```

## Licence

The code is [MIT](LICENSE). The models have [their own MIT licences](models/LICENSES.txt), and the pictures and font are [credited here](evals/CREDITS.md).
