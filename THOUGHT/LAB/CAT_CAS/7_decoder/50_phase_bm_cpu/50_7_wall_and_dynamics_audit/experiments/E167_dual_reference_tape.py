"""E167: the dual-reference audio tape.

FRAME: readout

OFF-FRAME: a physical tape-carrier test. It resolves the read/restore error; it does
not carry a family.

Each cell has three 0.05 s segments: phase-0 reference, data phase, phase-0 reference.
The two references measure the drift inside the same capture; the data phase is
corrected by linear interpolation. The inverse tape is the uncompute.

PREREG: goals/PREREG_E167_DUAL_REFERENCE_TAPE.md
"""
from __future__ import annotations

import json
import math
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E167_DUAL_REFERENCE_TAPE.md"
WORK = Path("/tmp/opencode/e167_dual_ref_tape")
SR = 48000
N = 256
FREQ = 1000.0
NT = 8
SEG = 0.05
CELL = 3.0 * SEG
LEAD = 0.30
CAP = 4
PLAY = "hw:1,0"
CAPTURE = "hw:2,0"
OUT = HERE / "E167_dual_reference_tape.json"


def setup():
    WORK.mkdir(parents=True, exist_ok=True)
    for cmd in (["amixer", "-c", "1", "cset", "numid=4", "128,128,0,0"],
                ["amixer", "-c", "2", "cset", "Capture,0", "46"],
                ["amixer", "-c", "2", "cset", "Input Source,0", "Line"]):
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def make_tape(phases, path):
    total = LEAD + NT * CELL + 0.3
    n = int(total * SR)
    t = np.arange(n) / SR
    phase = np.zeros(n, dtype=float)
    for i, ph in enumerate(phases):
        start = int((LEAD + i * CELL + SEG) * SR)
        phase[start:start + int(SEG * SR)] = ph
    ch0 = 0.25 * np.sin(2.0 * np.pi * FREQ * t + phase)
    ch1 = 0.25 * np.sin(2.0 * np.pi * FREQ * t)
    stereo = np.stack([ch0, ch1, np.zeros(n), np.zeros(n)], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(4)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def play_record(tag):
    tone = WORK / f"tape_{tag}.wav"
    cap = WORK / f"cap_{tag}.wav"
    ap = subprocess.Popen(["aplay", "-D", PLAY, str(tone)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.1)
    r = subprocess.run(["arecord", "-D", CAPTURE, "-f", "S16_LE", "-r", str(SR),
                        "-c", "2", "-d", str(CAP), str(cap)],
                       capture_output=True, text=True)
    try:
        arc = ap.wait(timeout=5)
    except subprocess.TimeoutExpired:
        ap.kill()
        arc = -1
    if arc != 0 or r.returncode != 0:
        return None
    with wave.open(str(cap), "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(float).reshape(-1, 2)


def tape_start(a):
    if a is None:
        return None
    mono = a[:, 0]
    win = int(0.010 * SR)
    env = np.convolve(np.abs(mono), np.ones(win) / win, mode="same")
    th = 0.2 * float(np.max(env))
    idx = np.flatnonzero(env > th)
    if idx.size == 0:
        return None
    return float(idx[0]) / SR


def seg_phase(a, start, n):
    t = np.arange(n) / SR
    z0 = np.sum(a[start:start + n, 0] * np.exp(-2j * np.pi * FREQ * t))
    z1 = np.sum(a[start:start + n, 1] * np.exp(-2j * np.pi * FREQ * t))
    return float(wrap(np.angle(z0) - np.angle(z1)))


def read_cells(a):
    t0 = tape_start(a)
    if t0 is None:
        return None, None
    n = int(0.030 * SR)
    ph = []
    amp = []
    for i in range(NT):
        s0 = int((t0 + i * CELL + 0.010) * SR)
        s1 = int((t0 + i * CELL + SEG + 0.010) * SR)
        s2 = int((t0 + i * CELL + 2 * SEG + 0.010) * SR)
        r0 = seg_phase(a, s0, n)
        d = seg_phase(a, s1, n)
        r1 = seg_phase(a, s2, n)
        # The data segment is in the middle; interpolate the drift.
        off = r0 + 0.5 * (r1 - r0)
        ph.append(float(wrap(d - off)))
        amp.append(float(min(abs(a[s1:s1 + n, 0]).mean(),
                             abs(a[s1:s1 + n, 1]).mean())))
    return np.array(ph), np.array(amp)


def mode_phases(mode, rng):
    if mode == "small":
        return np.array([2.0 * math.pi * (pow(15, i, N) / N) for i in range(NT)])
    if mode == "large":
        return np.array([2.0 * math.pi * (pow(3, i, N) / N) for i in range(NT)])
    return rng.uniform(0.0, 2.0 * math.pi, NT)


def main() -> int:
    setup()
    rng = np.random.default_rng(167)
    print("=" * 100)
    print("E167  DUAL-REFERENCE AUDIO TAPE")
    print("=" * 100)
    print(f"prereg {PREG.name}; {NT} cells x (ref,data,ref), {FREQ:.0f} Hz")

    make_tape(np.zeros(NT), WORK / "tape_zero.wav")
    z = play_record("zero")
    zph, zamp = read_cells(z)
    live = zph is not None and float(np.mean(zamp)) > 1e-6
    print(f"zero tape live={live} mean_amp={0.0 if zamp is None else float(np.mean(zamp)):.3f}")

    rows = []
    checks = [("the zero tape is detected", bool(live))]
    for mode in ("small", "large", "null"):
        ph = mode_phases(mode, rng)
        make_tape(ph, WORK / f"tape_{mode}_f.wav")
        make_tape(-ph, WORK / f"tape_{mode}_i.wav")
        f = play_record(f"{mode}_f")
        b = play_record(f"{mode}_i")
        fm, famp = read_cells(f)
        bm, bamp = read_cells(b)
        if fm is None or bm is None:
            print(f"{mode}: no capture")
            checks.append((f"{mode}: captured", False))
            continue
        read_f = np.array([wrap(x - y) for x, y in zip(fm - zph, ph)])
        residual = np.array([wrap(x + y) for x, y in zip(fm - zph, bm - zph)])
        err = float(np.max(np.abs(read_f)))
        rerr = float(np.max(np.abs(residual)))
        print(f"{mode:6s} read_err={err:.4f} restore_err={rerr:.4f} "
              f"mean_amp={float(np.mean(famp)):.3f}/{float(np.mean(bamp)):.3f}")
        rows.append({"mode": mode, "read_err": err, "restore_err": rerr,
                     "read_phase": read_f.tolist(), "residual": residual.tolist()})
        checks.append((f"{mode}: read error < 0.2 rad", err < 0.2))
        checks.append((f"{mode}: restoration residual < 0.2 rad", rerr < 0.2))
    if len(rows) == 3:
        errs = [r["read_err"] for r in rows]
        checks.append(("the three read errors agree within 0.1 rad",
                       max(errs) - min(errs) < 0.1))
    else:
        checks.append(("the three read errors agree within 0.1 rad", False))
    checks.append(("no jackpot, no general RSA, no poly(log N) claim", True))
    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    print("  dual references measure the drift inside each cell; the data phase is")
    print("  interpolated. the patterns are supplied; the tape does not compute them.")
    out = {"prereg": str(PREG), "cells": NT, "freq": FREQ, "seg_s": SEG,
           "live": bool(live), "rows": rows,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
