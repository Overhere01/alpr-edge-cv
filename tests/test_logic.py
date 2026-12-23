import csv
import hashlib
import json

import numpy as np
import pytest

from alpr import crop, edits, events, lookalike, track, vote, write_log

SIZE = (1000, 500)
SURE = [0.9] * 7


def drive(text, x0=100, x1=900, start=0.0, frames=30, y=200, width=100):
    """Sightings of one plate crossing the picture in a second."""
    return [(start + i / 30, [((x, y, x + width, y + 30), text, [0.9] * len(text))])
            for i, x in enumerate(np.linspace(x0, x1 - width, frames))]


def log(scans, **options):
    return events(track(scans), SIZE, **options)[0]


def test_one_entry_per_vehicle_with_direction_and_time():
    entry, = log(drive("KLM4827"))
    assert (entry["plate"], entry["direction"], entry["status"]) == ("KLM4827", "IN", "VERIFIED")
    assert 0.4 < entry["timestamp"] < 0.6
    assert log(drive("KLM4827", 900, 100))[0]["direction"] == "OUT"
    assert log(drive("KLM4827"), entering="left")[0]["direction"] == "OUT"


def test_vehicle_hidden_for_a_moment_is_logged_once():
    scans = drive("KLM4827")
    for i in range(12, 20):
        scans[i] = (scans[i][0], [])
    assert len(log(scans)) == 1


def test_same_plate_later_is_a_new_visit():
    assert len(log(drive("KLM4827") + drive("KLM4827", start=60))) == 2


def test_two_lanes_at_once_stay_apart():
    a, b = drive("KLM4827"), drive("BXT9073", 900, 100, y=400)
    found = log([(s, x + y) for (s, x), (_, y) in zip(a, b)])
    assert {(e["plate"], e["direction"]) for e in found} == {("KLM4827", "IN"), ("BXT9073", "OUT")}


def test_signs_and_brief_sightings_are_not_vehicles():
    sign = [(i / 30, [((500, 200, 600, 230), "GATE4B", [0.9] * 6)]) for i in range(60)]
    assert log(sign) == []
    found, brief = events(track(drive("KLM4827")[:2]), SIZE)
    assert found == [] and brief == 1


def test_small_plates_and_vehicles_that_turn_back_need_review():
    assert log(drive("KLM4827", width=60))[0]["reason"] == "plate too small to be sure"
    entry, = log(drive("KLM4827", 100, 450))
    assert entry["status"] == "NEEDS_REVIEW" and entry["direction"] == ""


def test_voting_outvotes_misreads_and_admits_doubt():
    text, confidence, problem = vote([("KLM4827", SURE)] * 8 + [("KLM4B27", SURE), ("KLM48", [0.9] * 5)])
    assert text == "KLM4827" and confidence > 0.7 and not problem
    assert vote([("KLM4827", SURE), ("KLM4B27", SURE)])[1] <= 0.5
    assert vote([]) == ("", 0.0, "no readable text")
    assert vote([("AB", [0.9, 0.9])])[2] == "no readable text"


def test_format_settles_letters_against_digits_but_invents_nothing():
    assert vote([("KLMO8Z7", SURE)] * 3, ["AAA9999"])[0] == "KLM0827"
    assert vote([("2YAB992", SURE)] * 3, ["AAA9999", "9AAA999"])[0] == "2YAB992"  # fewest swaps wins
    text, confidence, problem = vote([("KLMX827", SURE)] * 3, ["AAA9999"])
    assert problem and confidence == 0  # X looks like no digit


def test_shapes_nobody_can_tell_apart_go_to_a_person():
    assert lookalike("KLM4820") and not lookalike("KLM4820", ["AAA9999"])
    assert lookalike("KOM4820", ["AAA9999"]) == "O or Q"
    assert log(drive("KLM4820"))[0]["status"] == "NEEDS_REVIEW"
    assert log(drive("KLM4820"), formats=["AAA9999"])[0]["status"] == "VERIFIED"


@pytest.mark.parametrize("a,b,n", [("", "", 0), ("ABC", "ABC", 0), ("ABC", "ABD", 1), ("ABC", "AC", 1), ("ABC", "", 3)])
def test_edits(a, b, n):
    assert edits(a, b) == n


def test_crop_is_never_empty_even_off_the_edge():
    frame = np.zeros((50, 50, 3), np.uint8)
    for box in ((0, 0, 50, 50), (45, 45, 60, 60), (-5, -5, 3, 3), (10, 10, 10, 10), (70, 70, 90, 90), (-9, -9, -5, -5)):
        assert crop(frame, box).size


def test_hashed_log_uses_the_secret_and_never_shows_the_plate(tmp_path):
    found = log(drive("KLM4827"))
    out = tmp_path / "log.csv"
    write_log(out, found, key=b"a secret of enough length")
    text = out.read_text()
    row, = csv.DictReader(text.splitlines())
    assert "KLM4827" not in text and len(row["plate"]) == 64
    assert row["plate"] != hashlib.sha256(b"KLM4827").hexdigest()
    write_log(tmp_path / "log.json", found)
    assert json.loads((tmp_path / "log.json").read_text())[0]["plate"] == "KLM4827"
    assert not list(tmp_path.glob(".*"))
