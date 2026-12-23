"""The review page's server: the whole flow, then everything it must refuse."""

import csv
import json
import socket
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

import review
from review import serve

SAMPLE = Path(__file__).parent.parent / "assets/sample_gate.mp4"


@pytest.fixture
def ask(tmp_path):
    server = serve(tmp_path)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    home = f"127.0.0.1:{server.server_address[1]}"

    def ask(path, body=None, **headers):
        c = HTTPConnection(home, timeout=30)
        headers = {"Host": home, "Origin": f"http://{home}"} | headers
        data = json.dumps(body) if isinstance(body, dict) else body
        c.request("GET" if body is None else "POST", path, data, headers)
        r = c.getresponse()
        text = r.read()
        return r.status, json.loads(text) if r.headers["Content-Type"] == "application/json" else text

    ask.job, ask.port = server.RequestHandlerClass.job, server.server_address[1]
    yield ask
    server.shutdown()
    server.server_close()


RUN = {"entering": "right", "line": 0.5, "formats": "AAA9999, 9AAA999", "start": "2026-12-23T08:00"}


def finish(ask):
    for _ in range(600):
        state = ask("/status")[1]
        if state["state"] != "running":
            return state
        time.sleep(0.1)
    raise AssertionError("still running")


def test_from_video_to_corrected_log(ask):
    code, state = ask("/video", SAMPLE.read_bytes(), **{"X-Name": "gate%20one.mp4"})
    assert code == 200 and (state["state"], state["name"]) == ("loaded", "gate one.mp4")
    assert ask("/frame?at=0.5")[1][:2] == b"\xff\xd8"
    assert ask("/run", RUN)[1]["state"] == "running"
    assert ask("/video", b"x")[0] == 400  # not while one is running
    state = finish(ask)
    assert state["state"] == "ready" and len(state["vehicles"]) == 10, state["error"]
    assert ask("/picture?name=0-0.png")[1][:4] == b"\x89PNG"

    assert ask("/check", {"id": 0, "plate": "wtv 5834", "direction": "IN"})[0] == 200
    assert ask("/check", {"id": 1, "removed": True})[0] == 200
    rows = list(csv.DictReader(ask("/log.csv")[1].decode().splitlines()))
    assert len(rows) == 9
    assert (rows[0]["plate"], rows[0]["status"]) == ("WTV5834", "CHECKED") and rows[0]["reason"].startswith("read as ")
    assert rows[0]["timestamp"].startswith("2026-12-23T08:00:01")
    ask("/check", {"id": 1, "plate": "NTY0189", "direction": "OUT"})  # put back
    assert len(ask("/log.csv")[1].splitlines()) == 11

    for bad in ({"id": 0, "plate": ""}, {"id": 0, "plate": "=1+1"}, {"id": 99, "plate": "A"}, {"id": -1, "plate": "A"},
                {"id": 0, "plate": "A", "direction": "UP"}, {"plate": "A"}):
        assert ask("/check", bad)[0] == 400
    assert ask("/picture?name=../video")[0] == 404 and ask("/picture?name=video")[0] == 404


def test_stop_and_run_again(ask):
    ask("/video", SAMPLE.read_bytes())
    ask("/run", RUN)
    ask("/stop", {})
    assert finish(ask)["state"] == "loaded"
    assert ask("/run", RUN)[1]["state"] == "running"
    ask("/stop", {})
    finish(ask)


def test_other_websites_are_refused(ask):
    assert ask("/status", Host="evil.example")[0] == 403
    assert ask("/run", RUN, Origin="https://evil.example")[0] == 403
    assert ask("/run", RUN, Origin="null")[0] == 403


def test_bad_input_is_explained(ask):
    code, answer = ask("/video", b"not a video")
    assert code == 400 and "not a video" in answer["error"] and ask("/status")[1]["state"] == "empty"
    assert ask("/run", RUN)[0] == 400 and ask("/log.csv")[0] == 404 and ask("/frame")[0] == 404
    assert ask("/run", "[1]")[0] == 400 and ask("/run", "{")[0] == 400 and ask("/run", "x" * 20_000)[0] == 413
    ask.job.state = "loaded"
    for change in ({"line": 2}, {"line": "nan"}, {"entering": "sideways"}, {"formats": "AB9"}, {"start": "soon"}):
        assert ask("/run", RUN | change)[0] == 400


def test_starting_twice_opens_the_running_page(ask, monkeypatch, capsys):
    opened = []
    monkeypatch.setattr(review.webbrowser, "open", opened.append)
    monkeypatch.setattr(review.signal, "signal", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["review.py", "--port", str(ask.port)])
    review.main()
    assert opened == [f"http://127.0.0.1:{ask.port}"] and "already running" in capsys.readouterr().out

    with socket.create_server(("127.0.0.1", 0)) as other:  # some other program has the port
        monkeypatch.setattr(sys, "argv", ["review.py", "--port", str(other.getsockname()[1])])
        with pytest.raises(SystemExit, match="Could not start"):
            review.main()
    assert len(opened) == 1
