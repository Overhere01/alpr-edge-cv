"""A page for checking plates by eye, served only to this computer."""

import argparse
import json
import shutil
import signal
import sys
import tempfile
import threading
import webbrowser
from collections import defaultdict
from datetime import datetime
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import urlopen

import cv2

from alpr import check_formats, crop, process, read_video, write_log

PAGE = Path(__file__).parent / "review.html"
SHOWN = ("timestamp", "direction", "plate", "confidence", "reads", "status", "reason")


class Stopped(Exception):
    pass


class Job:
    """The one video being worked on. Everything lives in a temporary folder that is deleted on exit."""

    def __init__(self, folder):
        self.folder, self.lock = Path(folder), threading.Lock()
        self.clear()

    def clear(self):
        self.state, self.name, self.error = "empty", "", ""
        self.done = self.total = self.brief = 0
        self.found, self.problems, self.start, self.stop = [], [], None, False
        for old in self.folder.iterdir():
            old.unlink()

    @property
    def video(self):
        return self.folder / "video"

    def summary(self):
        return {
            "state": self.state, "name": self.name, "error": self.error, "done": self.done, "total": self.total,
            "brief": self.brief, "problems": self.problems,
            "vehicles": [{"id": i, "removed": e.get("removed", False), "pictures": e["pictures"],
                          **{k: e[k] for k in SHOWN}} for i, e in enumerate(self.found)] if self.state == "ready" else [],
        }

    def progress(self, n):
        self.done = n
        if self.stop:
            raise Stopped

    def run(self, entering, line, formats):
        try:
            found, self.brief = process(self.video, entering, line, formats, self.problems, self.progress)
            self.save_pictures(found)
            self.found, self.state = found, "ready"
        except Stopped:
            self.state = "loaded"
        except Exception as e:  # whatever went wrong, the page must say so and not wait for ever
            self.state, self.error = "loaded", str(e) or type(e).__name__

    def save_pictures(self, found):
        """Up to three views of each plate, because glare or a post can spoil any one of them."""
        wanted = defaultdict(list)
        for i, e in enumerate(found):
            hits = e["_hits"]
            views = [e["_best"], max(hits, key=lambda h: h[1][2] - h[1][0]), hits[len(hits) // 2]]
            views = list({h[0]: h for h in views}.values())
            e["pictures"] = len(views)
            for n, h in enumerate(views):
                wanted[h[0]].append((f"{i}-{n}.png", h[1]))
        for seconds, frame in read_video(self.video):
            if self.stop:
                raise Stopped
            for name, box in wanted.get(seconds, ()):
                cv2.imwrite(str(self.folder / name), crop(frame, box, 0.3))

    def check(self, i, plate, direction, removed):
        """Record what a person decided about one vehicle."""
        plate = "".join(plate.split()).upper()
        if not removed and not (plate.isascii() and plate.isalnum() and len(plate) <= 10):
            raise ValueError("A plate is 1 to 10 letters and digits.")
        if direction not in ("IN", "OUT", ""):
            raise ValueError("The direction must be IN, OUT or blank.")
        e = self.found[i]
        read = e.setdefault("read", e["plate"])  # what the tool said, kept so corrections can be traced
        if not removed:
            e.update(plate=plate, direction=direction, status="CHECKED", reason="" if plate == read else f"read as {read or 'nothing'}")
        e["removed"] = removed

    def log(self):
        path = self.folder / "log.csv"
        write_log(path, [e for e in self.found if not e.get("removed")], self.start)
        return path.read_bytes()


class Handler(BaseHTTPRequestHandler):
    job = None

    def log_message(self, *args):
        pass

    def reply(self, body, kind="application/json", code=200, **headers):
        if kind == "application/json":
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        self.wfile.write(body)

    def fail(self, message, code=400):
        self.close_connection = True  # some of the request may still be unread
        self.reply({"error": message}, code=code)

    def trusted(self):
        """Refuse other websites: a page open in the same browser could otherwise reach this server."""
        port = self.server.server_address[1]
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin in [f"http://{h}" for h in hosts] if self.command == "POST" else True)

    def do_GET(self):
        if not self.trusted():
            return self.fail("Not allowed.", 403)
        url, job = urlparse(self.path), self.job
        if url.path == "/":
            return self.reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        if url.path == "/status":
            return self.reply(job.summary())
        if url.path == "/frame" and job.state != "empty":
            try:
                at = min(1.0, max(0.0, float(parse_qs(url.query).get("at", ["0"])[0])))
            except ValueError:
                return self.fail("Bad position.")
            video = cv2.VideoCapture(str(job.video))
            video.set(cv2.CAP_PROP_POS_FRAMES, int(at * max(0, job.total - 2)))
            ok, frame = video.read()
            video.release()
            if ok:
                return self.reply(cv2.imencode(".jpg", frame)[1].tobytes(), "image/jpeg")
        if url.path == "/picture" and job.state == "ready":
            name = parse_qs(url.query).get("name", [""])[0]
            if name in {f"{i}-{n}.png" for i, e in enumerate(job.found) for n in range(e["pictures"])}:
                return self.reply((job.folder / name).read_bytes(), "image/png")
        if url.path == "/log.csv" and job.state == "ready":
            return self.reply(job.log(), "text/csv; charset=utf-8", Content_Disposition='attachment; filename="plate_log.csv"')
        self.fail("Not found.", 404)

    def do_POST(self):
        if not self.trusted():
            return self.fail("Not allowed.", 403)
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.fail("Missing length.", 411)
        try:
            with self.job.lock:
                if self.path == "/video":
                    self.take_video(size)
                elif size > 10_000:
                    return self.fail("Too large.", 413)
                else:
                    self.act(self.path, json.loads(self.rfile.read(size) or b"{}"))
            self.reply(self.job.summary())
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OSError) as e:
            self.fail(str(e) or "That did not work.")

    def take_video(self, size):
        job = self.job
        if job.state == "running":
            raise ValueError("Stop the current video first.")
        if size > shutil.disk_usage(job.folder).free * 0.9:
            raise ValueError("There is not enough free disk space for a working copy of this video.")
        job.clear()
        with job.video.open("wb") as f:
            while size and (part := self.rfile.read(min(size, 1 << 20))):
                f.write(part)
                size -= len(part)
        video = cv2.VideoCapture(str(job.video))
        ok, total = video.read()[0], int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.release()
        if size or not ok:
            job.clear()
            raise ValueError("That file is not a video that can be read.")
        job.name, job.total, job.state = unquote(self.headers.get("X-Name", "video"))[:200], total, "loaded"

    def act(self, path, data):
        job = self.job
        if path == "/run":
            if job.state not in ("loaded", "ready"):
                raise ValueError("Add a video first.")
            formats = check_formats([f for f in str(data["formats"]).split(",") if f.strip()])
            line, entering = float(data["line"]), data["entering"]
            if not 0 < line < 1 or entering not in ("left", "right", "up", "down"):
                raise ValueError("Set the gate line and direction first.")
            job.start = datetime.fromisoformat(data["start"]) if data.get("start") else None
            job.found, job.problems, job.error, job.done, job.stop, job.state = [], [], "", 0, False, "running"
            threading.Thread(target=job.run, args=(entering, line, formats), daemon=True).start()
        elif path == "/stop":
            job.stop = True
        elif path == "/check":
            if job.state != "ready" or not 0 <= int(data["id"]) < len(job.found):
                raise ValueError("That vehicle is no longer here.")
            job.check(int(data["id"]), str(data.get("plate", "")), data.get("direction", ""), bool(data.get("removed")))
        else:
            raise ValueError("Unknown request.")


def serve(folder, port=0):
    handler = type("LocalHandler", (Handler,), {"job": Job(folder)})
    return ThreadingHTTPServer(("127.0.0.1", port), handler)  # this computer only


def already_open(address):
    try:
        with urlopen(address, timeout=3) as page:
            return b"<title>Plate review</title>" in page.read()
    except (OSError, HTTPException):
        return False


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    a = p.parse_args()
    address = f"http://127.0.0.1:{a.port}"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit())  # so the temporary folder is deleted then too
    with tempfile.TemporaryDirectory(prefix="alpr-") as folder:
        try:
            server = serve(folder, a.port)
        except OSError as e:
            if already_open(address):
                print(f"The review page is already running, so nothing new was started: {address}")
                if not a.no_browser:
                    webbrowser.open(address)
                return
            sys.exit(f"Could not start on port {a.port}: {e.strerror}. Try --port with another number.")
        print(f"Review page: {address}\nPress Ctrl+C to stop. The video copy and pictures are deleted then.")
        if not a.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.RequestHandlerClass.job.stop = True


if __name__ == "__main__":
    main()
