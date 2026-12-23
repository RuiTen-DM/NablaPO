"""deploy/r1/robot_io.py without a robot: the remote's raw frame, button combinations, damping from either source, and
the shared memory between the control loop and the command process."""

import multiprocessing
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "r1"))
import robot_io as io  # noqa: E402


def frame(*keys, lx=0.0, rx=0.0, ry=0.0, ly=0.0):
    bits = sum(1 << io.BITS[k] for k in keys)
    return list(struct.pack("<2sH5f", b"\x55\x51", bits, lx, rx, ry, 0.0, ly).ljust(40, b"\0"))


def message(*keys):
    return SimpleNamespace(keys=sum(1 << io.BITS[k] for k in keys), lx=0.0, ly=0.0, rx=0.0, ry=0.0)


def test_frame():
    keys, lx, ly, rx, ry = io.parse_remote(frame("L2", "B", lx=0.25, rx=-0.5, ry=0.125, ly=1.0))
    assert keys == {"L2", "B"} and (lx, ly, rx, ry) == (0.25, 1.0, -0.5, 0.125)


def test_combo_needs_the_hold_and_fires_once():
    r, seen = io.Remote(), []
    for i in range(120):
        r.update(frame("L1", "R1") if i < 100 else frame(), None, 0.02 * i)
        seen.append(r.combo("L1", "R1", hold=1.0))
    assert seen.index(True) == 50 and sum(seen) == 1
    for i in range(120, 180):  # released: it can fire again
        r.update(frame("L1", "R1"), None, 0.02 * i)
        seen.append(r.combo("L1", "R1", hold=1.0))
    assert sum(seen) == 2


def test_short_press_does_not_switch():
    r = io.Remote()
    for i in range(200):
        r.update(frame("L1", "R1") if i % 40 < 35 else frame(), None, 0.02 * i)
        assert not r.combo("L1", "R1", hold=1.0)


def test_damping_from_either_source():
    for keys in (("L2", "B"), ("select",)):
        r = io.Remote()
        r.update(frame(*keys), None, 0.0)
        assert r.estop
        r = io.Remote()
        r.update(frame("R2"), message(*keys), 0.0)
        assert r.estop
    r = io.Remote()
    r.update(frame("B"), None, 0.0)
    assert not r.estop


def test_lost_remote():
    r = io.Remote()
    r.update(frame(ly=0.8), None, 0.0)
    assert r.alive and r.sticks == (np.float32(0.8), 0.0, 0.0)
    r.update(None, None, 0.3)  # no new state for a moment: the last frame holds
    assert r.alive and r.sticks[0] > 0.7
    r.update([0] * 40, None, 0.6)
    assert not r.alive and r.sticks == (0.0, 0.0, 0.0) and not r.keys


def test_bad_sticks_are_ignored():
    for v in (float("nan"), 7.0):
        r = io.Remote()
        r.update(frame(ly=v), None, 0.0)
        assert r.sticks == (0.0, 0.0, 0.0)


def test_command_box():
    box, n = io.CommandBox(multiprocessing.get_context("spawn")), io.N
    for i in range(3):
        box.put(np.full(n, i), np.full(n, 10.0 + i), np.full(n, 20.0 + i))
        seq, x = box.get()
        assert seq == i + 1 and x == [i] * n + [10.0 + i] * n + [20.0 + i] * n
