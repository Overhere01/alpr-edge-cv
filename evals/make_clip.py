"""Build gate clips with exact answers: real car photos carrying invented plate numbers (see CREDITS.md).

The photographers had already blanked out the real plates.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
W, H, FPS = 1920, 1080, 30
POST = (900, 960)  # hides plates just as they reach the line in the middle
CORNERS = json.loads((HERE / "source/corners.json").read_text())
LETTERS, DIGITS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789"  # O, I and Q too, to make it hard


def plate_picture(text):
    font = ImageFont.truetype(str(HERE / "source/BarlowCondensed-SemiBold.ttf"), 118)
    picture = Image.new("RGB", (520, 120), (238, 240, 240))
    draw = ImageDraw.Draw(picture)
    draw.rounded_rectangle((3, 3, 516, 116), 10, outline=(40, 40, 40), width=3)
    step = 480 / len(text)
    for i, ch in enumerate(text):
        draw.text((20 + step * (i + 0.5), 60), ch, font=font, fill=(25, 30, 60), anchor="mm")
    return np.array(picture)[..., ::-1]


def vehicle(rng, i):
    layout = ("AAA9999", "9AAA999")[rng.integers(2)]
    text = "".join(rng.choice(list(LETTERS if c == "A" else DIGITS)) for c in layout)
    name = rng.choice(list(CORNERS))
    image = cv2.imread(str(HERE / f"source/{name}.jpg"))
    plate = plate_picture(text)
    if dirty := rng.random() < 0.15:
        mud = cv2.GaussianBlur(rng.random((120, 520)).astype(np.float32), (0, 0), 18)
        mud = np.clip((mud - np.median(mud)) * 30, 0, 0.85)[..., None]
        plate = (plate * (1 - mud) + np.array([60, 80, 100]) * mud).astype(np.uint8)
    corners = np.float32(CORNERS[name])
    big = 2  # draw the plate at twice the size so its letters stay sharp until the clip is scaled
    image = cv2.resize(image, None, fx=big, fy=big)
    move = cv2.getPerspectiveTransform(np.float32([[0, 0], [520, 0], [520, 120], [0, 120]]), corners * big)
    size = image.shape[1::-1]
    on = cv2.warpPerspective(np.full((120, 520), 255, np.uint8), move, size) > 127
    image[on] = cv2.warpPerspective(plate, move, size, flags=cv2.INTER_AREA)[on]
    entering = bool(rng.random() < 0.5)
    height = rng.uniform(380, 500)
    k = height / image.shape[0]
    speed = rng.uniform(550, 1100)  # pixels a second
    image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    image = cv2.blur(image, (max(1, int(speed / FPS * 0.2)), 1))  # shutter open for a fifth of each frame
    image = np.clip(image * rng.uniform(0.45, 1.15), 0, 255).astype(np.uint8)
    px, py = corners.mean(0) * big * k
    return {"image": image, "plate": text, "entering": entering, "speed": speed, "px": px, "py": py,
            "y": 810 if entering else 280, "width": float(np.ptp(corners[:, 0]) * big * k), "dirty": bool(dirty)}


def make(path, count, seed):
    rng = np.random.default_rng(seed)
    cars, free, start = [], {True: 0.0, False: 0.0}, 0.0
    for i in range(count):
        c = vehicle(rng, i)
        # The next car in a lane waits until the one before it is well clear.
        c["t0"] = max(start, free[c["entering"]])
        start = c["t0"] + 0.3
        c["length"] = (W + c["image"].shape[1]) / c["speed"]
        free[c["entering"]] = c["t0"] + c["length"] + 0.1
        cars.append(c)
        travel = W / 2 + (c["image"].shape[1] - c["px"] if c["entering"] else c["px"])
        c["cross"] = c["t0"] + travel / c["speed"]
    total = int(max(c["t0"] + c["length"] for c in cars) * FPS) + 10
    noise = [rng.normal(0, 5, (H, W, 1)).astype(np.int8) for _ in range(4)]
    glare = rng.random((total, 2)) < 0.25  # headlight or sun flash over part of the plate
    spots = rng.uniform(-0.5, 0.5, (total, 2))
    road = np.repeat(np.linspace(120, 80, H)[:, None, None] * np.array([1, 1, 1.02]), W, 1).astype(np.uint8)
    road[525:535] = 190
    cv2.rectangle(road, (1500, 500), (1760, 570), (235, 235, 235), -1)  # a sign that is not a plate
    cv2.putText(road, "GATE 4B", (1520, 553), cv2.FONT_HERSHEY_DUPLEX, 1.6, (40, 40, 40), 3, cv2.LINE_AA)

    def draw(n):
        frame = road.copy()
        for c in cars:
            t = n / FPS - c["t0"]
            if not 0 <= t < c["length"]:
                continue
            h, w = c["image"].shape[:2]
            x = int(-w + c["speed"] * t if c["entering"] else W - c["speed"] * t)
            y = int(c["y"] - h / 2 + 4 * np.sin(n / 5 + c["py"]))
            y0, y1, x0, x1 = max(0, y), min(H, y + h), max(0, x), min(W, x + w)
            if x1 <= x0:
                continue
            frame[y0:y1, x0:x1] = c["image"][y0 - y:y1 - y, x0 - x:x1 - x]
            lane = int(c["entering"])
            if glare[n, lane]:
                spot = np.zeros((H // 4, W // 4), np.float32)
                centre = int((x + c["px"] + spots[n, lane] * c["width"]) / 4), int((y + c["py"]) / 4)
                cv2.circle(spot, centre, int(c["width"] / 16), 1.0, -1)
                spot = cv2.resize(cv2.GaussianBlur(spot, (0, 0), 4), (W, H))[..., None]
                frame = np.clip(frame + spot * 230, 0, 255).astype(np.uint8)
        frame[:, POST[0]:POST[1]] = (60, 65, 70)
        return np.clip(frame.astype(np.int16) + noise[n % 4], 0, 255).astype(np.uint8)

    out = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-c:v", "libx264", "-preset", "veryfast", "-crf", "27",
         "-colorspace", "bt709", str(path)], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(8) as pool:
        for first in range(0, total, 16):  # a few at once keeps memory low
            for frame in pool.map(draw, range(first, min(first + 16, total))):
                out.stdin.write(frame)
    out.stdin.close()
    if out.wait():
        raise SystemExit("ffmpeg could not write the clip")
    answers = [{"plate": c["plate"], "direction": "IN" if c["entering"] else "OUT", "crossed": round(float(c["cross"]), 2),
                "plate_width": round(c["width"]), "dirty": c["dirty"]} for c in sorted(cars, key=lambda c: c["cross"])]
    path.with_suffix(".answers.json").write_text(json.dumps(answers, indent=1) + "\n")
    print(f"{path.name}: {len(cars)} vehicles, {total / FPS:.0f} seconds")


if __name__ == "__main__":
    (HERE / "out").mkdir(exist_ok=True)
    if "demo" in sys.argv:
        make(HERE.parent / "assets/sample_gate.mp4", 10, 1)
    else:
        make(HERE / "out/test_gate.mp4", 60, 5)
