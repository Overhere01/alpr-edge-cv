"""Read license plates from gate video into a log, entirely on this computer."""

import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODELS = Path(__file__).parent / "models"
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
MIN_DETECTION = 0.4
MIN_READS = 3
MIN_CONFIDENCE = 0.65
MIN_WIDTH = 80  # pixels; the reader is unreliable on plates smaller than this
LENGTHS = range(4, 9)  # characters on a plate when no --format is given
MERGE_SECONDS = 3
# Pairs that look alike. Used only where a --format says a letter or a digit must be there.
TWINS = {"0": "ODQ", "1": "IL", "2": "Z", "4": "A", "5": "S", "6": "G", "7": "T", "8": "B"}
FIELDS = ("timestamp", "direction", "plate", "confidence", "reads", "status", "reason", "first_seen", "last_seen")


# --- finding and reading plates ------------------------------------------------------------------


def _session(name):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1  # frames are processed in parallel instead
    options.enable_cpu_mem_arena = options.enable_mem_pattern = False  # far less memory, same speed
    # CPU only: on Core ML the plate finder errors on any frame without a plate.
    return ort.InferenceSession(str(MODELS / name), options, providers=["CPUExecutionProvider"])


class Finder:
    def __init__(self):
        self.model = _session("plate_yolov9_s-608.onnx")

    def __call__(self, frame):
        """Boxes (x0, y0, x1, y1) of the plates in a frame."""
        n = 608
        h, w = frame.shape[:2]
        k = n / max(w, h)
        sw, sh = round(w * k), round(h * k)
        left, top = (n - sw) // 2, (n - sh) // 2
        canvas = np.full((n, n, 3), 114, np.uint8)
        canvas[top:top + sh, left:left + sw] = cv2.resize(frame, (sw, sh))
        tensor = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        rows = self.model.run(None, {"images": tensor})[0]  # batch, x0, y0, x1, y1, class, confidence
        return [
            tuple(float((r[i] - (left, top)[(i - 1) % 2]) / k) for i in range(1, 5))
            for r in rows if r[6] >= MIN_DETECTION
        ]


class Reader:
    def __init__(self):
        self.model = _session("reader_cct_s_v2.onnx")

    def __call__(self, image):
        """(text, confidence of each character) for a picture of one plate."""
        small = cv2.cvtColor(cv2.resize(image, (128, 64), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        slots = self.model.run(["plate"], {"input": small[None]})[0][0]
        pairs = [(ALPHABET[s.argmax()], float(s.max())) for s in slots]
        pairs = [p for p in pairs if p[0] != "_"]
        return "".join(c for c, _ in pairs), [p for _, p in pairs]


def crop(frame, box, margin=0.1):
    """The plate with a little of its surroundings, which the reader needs to do its best."""
    # Undoing the camera angle first was tried and did not help; see the README.
    h, w = frame.shape[:2]
    px, py = (box[2] - box[0]) * margin, (box[3] - box[1]) * margin
    x0, y0 = min(w - 1, max(0, int(box[0] - px))), min(h - 1, max(0, int(box[1] - py)))
    return frame[y0:max(y0 + 1, min(h, int(box[3] + py) + 1)), x0:max(x0 + 1, min(w, int(box[2] + px) + 1))]


def read_video(path, problems=None):
    """Yield (seconds, frame). OpenCV turns phone video upright by itself."""
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError(f"{path} is not a video that can be read.")
    try:
        fps, expected, n = video.get(cv2.CAP_PROP_FPS) or 30, video.get(cv2.CAP_PROP_FRAME_COUNT), 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            # The file's own clock, so variable frame rates keep correct times.
            clock = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield (clock if clock > 0 or n == 0 else n / fps), frame
            n += 1
        if not n:
            raise ValueError(f"No frames could be read from {path}.")
        if problems is not None and n < expected * 0.98:
            problems.append(f"Only {n} of about {expected:.0f} frames could be read. The video may be damaged.")
    finally:
        video.release()


def scan(frames, look):
    """Run look(frame) on several frames at a time. Returns [(seconds, result)] in order."""
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    results, waiting = [], deque()
    with ThreadPoolExecutor(workers) as pool:
        for seconds, frame in frames:
            waiting.append((seconds, pool.submit(look, frame)))
            if len(waiting) >= workers * 2:  # keeps memory flat on long videos
                s, job = waiting.popleft()
                results.append((s, job.result()))
        results += [(s, job.result()) for s, job in waiting]
    return results


def make_look():
    find, read = Finder(), Reader()
    return lambda frame: [(box, *read(crop(frame, box))) for box in find(frame)]


# --- one event per vehicle -----------------------------------------------------------------------


def track(scans, max_gap=1.0):
    """Join sightings of the same plate. Each track is [(seconds, box, text, character confidences)]."""
    done, live = [], []
    for now, found in scans:
        done += [t for t in live if now - t[-1][0] > max_gap]
        live = [t for t in live if now - t[-1][0] <= max_gap]
        pairs = sorted((d, i, j) for i, f in enumerate(found) for j, t in enumerate(live)
                       if (d := _distance(f[0], t, now)) < 1)
        used_i, used_j = set(), set()
        for _, i, j in pairs:
            if i not in used_i and j not in used_j:
                used_i.add(i), used_j.add(j)
                live[j].append((now, *found[i]))
        live += [[(now, *f)] for i, f in enumerate(found) if i not in used_i]
    return done + live


def _centre(box):
    return np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])


def _distance(box, t, now):
    """How far the box is from where the track should be by now, in plate widths."""
    recent = t[-20:]
    # Skip the newest sightings: a plate sliding behind something shrinks, which looks like slowing down.
    steady = recent[:-5] if len(recent) > 10 else recent
    first, last = steady[0], steady[-1]
    where = _centre(last[1])
    if last[0] > first[0]:
        where = where + (where - _centre(first[1])) / (last[0] - first[0]) * (now - last[0])
    a, b = box[2] - box[0], float(np.median([r[1][2] - r[1][0] for r in recent]))
    if max(a, b) > 3 * min(a, b):
        return float("inf")
    return float(np.linalg.norm(_centre(box) - where)) / max(a, b)


def vote(reads, formats=()):
    """Combine many reads of one plate: (text, confidence, problem). Each read is (text, character confidences)."""
    lengths = {len(f) for f in formats} or LENGTHS
    usable = [(t, c) for t, c in reads if len(t) in lengths]
    if not usable:
        return "", 0.0, "no readable text"
    by_length = Counter()
    for _, c in usable:
        by_length[len(c)] += sum(c) / len(c)
    size, weight = by_length.most_common(1)[0]
    agreed = weight / sum(by_length.values())
    slots = [Counter() for _ in range(size)]
    for text, conf in usable:
        if len(text) == size:
            for slot, ch, p in zip(slots, text, conf):
                slot[ch] += p

    def pick(slot, kind):
        """(character, its share of the votes, share that needed no swap) for the kind the format wants."""
        scores, direct = defaultdict(float), defaultdict(float)
        for ch, p in slot.items():
            if kind is None or ch.isdigit() == (kind == "9"):
                scores[ch] += p
                direct[ch] += p
            else:
                for twin in TWINS.get(ch, "")[:1] if ch.isdigit() else [d for d, letters in TWINS.items() if ch in letters]:
                    scores[twin] += p
        best = max(scores, key=scores.get, default="")
        total = sum(slot.values())
        return best, scores[best] / total if best else 0.0, direct[best] / total if best else 0.0

    # The format that needs the fewest swaps wins. A plate is only as certain as its least certain character.
    choices = []
    for f in [f for f in formats if len(f) == size] or [[None] * size]:
        chars, shares, unswapped = zip(*(pick(slot, kind) for slot, kind in zip(slots, f)))
        if all(chars):
            choices.append((sum(unswapped), min(shares), "".join(chars)))
    if not choices:
        return "".join(slot.most_common(1)[0][0] for slot in slots), 0.0, "does not match the plate format"
    _, confidence, text = max(choices)
    return text, round(confidence * agreed, 3), ""


def lookalike(text, formats=()):
    """Characters nobody could be sure of from the picture, unless a format says which kind belongs there."""
    # Without a format 0, O and Q are one shape, and so are 1 and I. A format settles all but O against Q.
    settled = any(len(f) == len(text) and all(ch.isdigit() == (k == "9") for ch, k in zip(text, f)) for f in formats)
    for ch in text:
        if ch in ("OQ" if settled else "0OQ1I"):
            return "O or Q" if settled else "0, O or Q" if ch in "0OQ" else "1 or I"
    return ""


def edits(a, b):
    """Letters to add, drop or change to turn a into b."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        above, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            above, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, above + (x != y))
    return row[-1]


def crossing(t, size, entering, line):
    """(seconds, "IN" or "OUT") when the plate crosses the line, or None. The last crossing counts."""
    axis = 0 if entering in ("left", "right") else 1
    limit = line * size[axis]
    found = None
    for (s0, b0, *_), (s1, b1, *_) in zip(t, t[1:]):
        p0, p1 = _centre(b0)[axis], _centre(b1)[axis]
        if (p0 < limit) != (p1 < limit):
            forward = p1 > p0
            found = s0 + (s1 - s0) * (limit - p0) / (p1 - p0), "IN" if forward == (entering in ("right", "down")) else "OUT"
    return found


def events(tracks, size, entering="right", line=0.5, formats=()):
    """One log entry per vehicle pass, in time order, and the number of sightings too brief to log."""
    def heading(t):
        return np.sign((_centre(t[-1][1]) - _centre(t[0][1]))[0 if entering in ("left", "right") else 1])

    # A plate lost behind something can come back as a new track. Join the pieces before voting.
    def same(a, b):
        return bool(a and b) and (edits(a, b) <= 1 or a in b or b in a)

    merged, brief = [], 0
    for t in sorted(tracks, key=lambda t: t[0][0]):
        travelled = np.linalg.norm(_centre(t[-1][1]) - _centre(t[0][1]))
        if len(t) >= MIN_READS and travelled < t[0][1][2] - t[0][1][0]:
            continue  # it stayed put: a sign or a parked car
        text = vote([r[2:] for r in t], formats)[0]
        for m in reversed(merged):
            if (t[0][0] - m["hits"][-1][0] <= MERGE_SECONDS and heading(t) == heading(m["hits"])
                    and same(text, m["text"])):
                m["hits"] = sorted(m["hits"] + t, key=lambda h: h[0])
                m["text"] = max(text, m["text"], key=len)
                break
        else:
            merged.append({"hits": t, "text": text})

    out = []
    for hits in (m["hits"] for m in merged):
        crossed = crossing(hits, size, entering, line)
        if not crossed and len(hits) < MIN_READS:
            brief += 1
            continue
        reads = [r[2:] for r in hits if r[2]]
        text, confidence, problem = vote(reads, formats)
        if not problem and len(reads) < MIN_READS:
            problem = "too few reads"
        if not problem and np.median([h[1][2] - h[1][0] for h in hits]) < MIN_WIDTH:
            problem = "plate too small to be sure"
        if not problem and confidence < MIN_CONFIDENCE:
            problem = "reads disagree"
        if not problem and (shape := lookalike(text, formats)):
            problem = f"could be {shape}"
        if not problem and not crossed:
            problem = "did not cross the line"
        best = max(hits, key=lambda r: sum(r[3]) / len(r[3]) if r[3] else 0)
        out.append({
            "timestamp": crossed[0] if crossed else hits[0][0], "direction": crossed[1] if crossed else "",
            "plate": text, "confidence": confidence, "reads": len(reads),
            "status": "NEEDS_REVIEW" if problem else "VERIFIED", "reason": problem,
            "first_seen": hits[0][0], "last_seen": hits[-1][0], "_hits": hits, "_best": best,
        })
    return sorted(out, key=lambda e: e["timestamp"]), brief


def process(video, entering="right", line=0.5, formats=(), problems=None, progress=None):
    """Read a whole video: (one entry per vehicle, number of sightings too brief to log)."""
    size = []

    def frames():
        for n, (seconds, frame) in enumerate(read_video(video, problems), 1):
            size[:] = frame.shape[1::-1]
            if progress:
                progress(n)
            yield seconds, frame

    scans = scan(frames(), make_look())
    return events(track(scans), size, entering, line, formats)


def check_formats(formats):
    formats = [f.strip().upper() for f in formats]
    if bad := [f for f in formats if not re.fullmatch("[A9]{2,10}", f)]:
        raise ValueError(f"{bad[0]}: use only A for a letter and 9 for a digit, 2 to 10 long")
    return formats


# --- output --------------------------------------------------------------------------------------


def write_log(path, found, start=None, key=None):
    def when(seconds):
        return (start + timedelta(seconds=seconds)).isoformat(timespec="milliseconds") if start else round(seconds, 2)

    rows = []
    for e in found:
        row = {f: e[f] for f in FIELDS} | {f: when(e[f]) for f in ("timestamp", "first_seen", "last_seen")}
        if key and row["plate"]:
            # Keyed, because a plain SHA-256 of something as short as a plate can be reversed by trying them all.
            row["plate"] = hmac.new(key, row["plate"].encode(), hashlib.sha256).hexdigest()
        rows.append(row)
    partial = path.with_name(f".{path.name}.partial")
    try:
        with partial.open("w", newline="") as f:
            if path.suffix.lower() == ".json":
                json.dump(rows, f, indent=2)
                f.write("\n")
            else:
                writer = csv.DictWriter(f, FIELDS)
                writer.writeheader()
                writer.writerows(rows)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def save_pictures(video, found, crops=None, preview=None):
    """Read the video again to save a crop of each entry that needs review, an annotated video, or both."""
    wanted = {e["_best"][0]: (n, e) for n, e in enumerate(found, 1) if e["status"] == "NEEDS_REVIEW"} if crops else {}
    boxes = defaultdict(list)
    for e in found:
        for h in e["_hits"]:
            boxes[h[0]].append((h[1], e))
    writer = None
    if crops:
        crops.mkdir(parents=True, exist_ok=True)
    try:
        for seconds, frame in read_video(video):
            if seconds in wanted:
                n, e = wanted[seconds]
                cv2.imwrite(str(crops / f"{n:04d}_{e['timestamp']:.2f}s.png"), crop(frame, e["_best"][1], 0.3))
            if not preview:
                continue
            if writer is None:
                fps = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(str(preview), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame.shape[1::-1])
                if not writer.isOpened():
                    raise ValueError(f"{preview} could not be written.")
            for box, e in boxes[seconds]:
                colour = (80, 200, 80) if e["status"] == "VERIFIED" else (0, 165, 255)
                x0, y0, x1, y1 = map(int, box)
                label = f"{e['plate'] or '?'} {e['direction']}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 1.1, 2)
                cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 3)
                cv2.rectangle(frame, (x0, y0 - th - 22), (x0 + tw + 12, y0 - 4), colour, -1)
                cv2.putText(frame, label, (x0 + 6, y0 - 13), cv2.FONT_HERSHEY_DUPLEX, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        if writer:
            writer.release()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--out", type=Path, help="log to write, .csv or .json (default: <video>_log.csv next to the video)")
    p.add_argument("--in", dest="entering", choices=("left", "right", "up", "down"), default="right",
                   help="which way vehicles move across the picture when they enter")
    p.add_argument("--line", type=float, default=0.5, help="where the gate is, from 0 to 1 across the picture")
    p.add_argument("--format", action="append", default=[], metavar="AAA9999",
                   help="a plate layout to expect, A for a letter and 9 for a digit; repeat for more than one")
    p.add_argument("--start", type=datetime.fromisoformat, help="when the recording began, such as 2026-12-23T08:00")
    p.add_argument("--hash-key", type=Path, metavar="FILE", help="log scrambled plates, using the secret in this file")
    p.add_argument("--review-crops", type=Path, metavar="FOLDER", help="save a picture of each plate that needs review")
    p.add_argument("--preview", type=Path, metavar="MP4", help="save a copy of the video with the plates marked")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    out = a.out or a.video.with_name(f"{a.video.stem}_log.csv")
    if out.suffix.lower() not in (".csv", ".json"):
        p.error("--out must end in .csv or .json")
    if not 0 < a.line < 1:
        p.error("--line must be between 0 and 1")
    try:
        formats = check_formats(a.format)
    except ValueError as e:
        p.error(f"--format {e}")
    if a.hash_key and (a.review_crops or a.preview):
        p.error("--hash-key hides plates, but --review-crops and --preview would show them")
    if a.preview and a.preview.suffix.lower() != ".mp4":
        p.error("--preview must end in .mp4")
    try:
        key = a.hash_key.read_bytes().strip() if a.hash_key else None
        if key is not None and len(key) < 16:
            raise ValueError(f"The secret in {a.hash_key} is too short. Make one with: openssl rand -hex 32 > {a.hash_key}")
        if not a.video.is_file():
            raise ValueError(f"{a.video} does not exist.")
        for path in filter(None, (out, a.preview)):
            if path.exists() and path.samefile(a.video):
                raise ValueError("The output would replace the video. Choose another name.")
            if path.exists() and not a.overwrite:
                raise ValueError(f"{path} already exists. Pass --overwrite to replace it.")
        problems = []
        found, brief = process(a.video, a.entering, a.line, formats, problems)
        out.parent.mkdir(parents=True, exist_ok=True)
        write_log(out, found, a.start, key)
        if a.review_crops or a.preview:
            save_pictures(a.video, found, a.review_crops, a.preview)
    except (ValueError, OSError) as e:
        sys.exit(f"Error: {e}")
    review = sum(e["status"] == "NEEDS_REVIEW" for e in found)
    print(f"{len(found)} vehicles logged to {out}, {review} of them for a person to check.")
    if brief:
        print(f"{brief} sightings were too brief to log.")
    for problem in problems:
        print("Warning:", problem)


if __name__ == "__main__":
    main()
