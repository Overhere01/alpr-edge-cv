"""Score the plate reader on the 60-vehicle test clip, and time it on the demo clip."""

import json
import sys
import time
from pathlib import Path

import alpr
from alpr import Finder, Reader, crop, edits, events, make_look, read_video, scan, track

HERE = Path(__file__).parent
FORMATS = ("AAA9999", "9AAA999")


def match(found, answers):
    """Pair each real vehicle with the log entries for it: same direction, crossing within 0.4 seconds."""
    spare, pairs = list(found), []
    for a in answers:
        mine = [e for e in spare if e["direction"] == a["direction"] and abs(e["timestamp"] - a["crossed"]) < 0.4]
        spare = [e for e in spare if e not in mine]
        pairs.append((a, mine))
    return pairs, spare


def percent(part, whole):
    return f"{part}/{whole} ({part / whole:.0%})"


def main():
    clip = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out/test_gate.mp4"
    answers = json.loads(clip.with_suffix(".answers.json").read_text())
    size = next(read_video(clip))[1].shape[1::-1]
    scans = scan(read_video(clip), make_look())

    clear = [a for a in answers if a["plate_width"] >= 80]
    print("| Setup | All plates | Plates 80+ pixels wide | Marked verified | Verified but wrong |")
    print("| --- | --- | --- | --- | --- |")
    for name, formats in (("Voting across frames", ()), ("Voting and `--format`", FORMATS)):
        found, _ = events(track(scans), size, formats=formats)
        pairs, extra = match(found, answers)
        right = [a for a, mine in pairs if any(e["plate"] == a["plate"] for e in mine)]
        sure = [(a, e) for a, mine in pairs for e in mine if e["status"] == "VERIFIED"]
        if not formats:
            # The same reads without voting: whichever one frame is nearest the middle of each vehicle's track.
            single = [a for a, mine in pairs if mine and (h := mine[0]["_hits"])[len(h) // 4][2] == a["plate"]]
            print(f"| One frame, no voting | {percent(len(single), len(answers))} | "
                  f"{percent(sum(a in clear for a in single), len(clear))} | – | – |")
        print(f"| {name} | {percent(len(right), len(answers))} | {percent(sum(a in clear for a in right), len(clear))} | "
              f"{len(sure)} | {sum(e['plate'] != a['plate'] for a, e in sure)} |")

    letters = sum(len(a["plate"]) for a in answers)
    wrong = sum(min((edits(e["plate"], a["plate"]) for e in mine), default=len(a["plate"])) for a, mine in pairs)
    seen = sum(any(e["reads"] >= alpr.MIN_READS for e in mine) for _, mine in pairs)
    print(f"\nWith every step on: vehicles found {percent(seen, len(answers))}, characters wrong {wrong / letters:.1%}, "
          f"logged twice {sum(len(mine) > 1 for _, mine in pairs)}, entries for nothing {len(extra)}")
    print("Missed or misread:", ", ".join(
        f"{a['plate']} as {mine[0]['plate'] or '(nothing)'} ({a['plate_width']}px)" if mine else f"{a['plate']} not found"
        for a, mine in pairs if not any(e["plate"] == a["plate"] for e in mine)))

    demo = HERE.parent / "assets/sample_gate.mp4"
    start = time.perf_counter()
    frames = len(scan(read_video(demo), make_look()))
    fps = frames / (time.perf_counter() - start)
    find, read = Finder(), Reader()
    frame = [f for _, f in read_video(demo)][100]
    box = find(frame)[0]
    steps = {}
    for name, step in (("find", lambda: find(frame)), ("read", lambda: read(crop(frame, box)))):
        times = []
        for _ in range(100):
            start = time.perf_counter()
            step()
            times.append(time.perf_counter() - start)
        steps[name] = sorted(times)[94] * 1000
    print(f"\nSpeed: {fps:.0f} frames a second at {size[0]}x{size[1]}. One frame on its own, 95th percentile: "
          + ", ".join(f"{k} {v:.1f} ms" for k, v in steps.items()))


if __name__ == "__main__":
    main()
