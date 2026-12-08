"""E67: the analog ACZ at N=256 and the orientation control.

FRAME: calibration

CONSTRUCTION INPUTS: the EVO4 playback (hw:1,0), the HDA line-in capture (hw:2,0), a
stereo tone at f_k = k f_s / N with channel 1 delayed by d samples, and the d = 0
reference.

VERIFICATION INPUTS: the tone ratio, the phase fit d, the ACZ recovery, the fixed-scan
recovery, the null, and the reference drift.

PREREG: goals/PREREG_E67_AUDIO_256.md, declared before the first E67 tone.

The secret is the digital delay d = 23 at N = 64. The lock-in phase difference between
the two channels is -2 pi k d / N plus the channel mismatch; the d = 0 run subtracts the
mismatch. The ACZ uses the measured cosine at the k it chooses; the scan uses all k.
"""
from __future__ import annotations

import json
import math
import statistics
import subprocess
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E67_AUDIO_256.md"
WORK = Path("/tmp/opencode/e67_audio")
SR = 48000
N = 256
D = 91
ORI = 165
F0 = 187.5
KMAX = 128
TONE = 0.5
CAMPAIGN = 1.0
PLAY = "hw:1,0"
CAP = "hw:2,0"
REPS = 1
SIGMA = 0.1


def setup():
    WORK.mkdir(parents=True, exist_ok=True)
    for cmd in (["amixer", "-c", "1", "cset", "numid=4", "128,128,0,0"],
                ["amixer", "-c", "2", "cset", "Capture,0", "46"],
                ["amixer", "-c", "2", "cset", "Input Source,0", "Line"]):
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wrap(x):
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def make_tone(k, d, path):
    f = k * F0
    n = int(TONE * SR)
    t = np.arange(n) / SR
    ph = 2.0 * np.pi * f * t
    ch0 = 0.5 * np.sin(ph)
    ch1 = 0.5 * np.sin(ph - 2.0 * np.pi * k * d / N)
    stereo = np.stack([ch0, ch1, np.zeros(n), np.zeros(n)], axis=1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(4)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def play_record(k, d, tag):
    tone = WORK / f"tone_{tag}.wav"
    cap = WORK / f"cap_{tag}.wav"
    make_tone(k, d, tone)
    ap = subprocess.Popen(["aplay", "-D", PLAY, str(tone)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.1)
    r = subprocess.run(["arecord", "-D", CAP, "-f", "S16_LE", "-r", str(SR),
                        "-c", "2", "-d", str(int(CAMPAIGN)), str(cap)],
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


def phase_at(a, f):
    if a is None or len(a) < int(0.1 * SR):
        return None
    mono = a.mean(axis=1)
    blk = int(0.01 * SR)
    rms = np.array([np.sqrt(np.mean(mono[i:i + blk] ** 2))
                    for i in range(0, len(mono) - blk, blk)])
    if rms.max() < 1e-6:
        return None
    idx = np.flatnonzero(rms > 0.2 * rms.max())
    start = int(idx[0]) * blk
    end = (int(idx[-1]) + 1) * blk
    win = int(0.2 * SR)
    t0 = start + max(0, (end - start - win) // 2)
    n = min(win, len(a) - t0)
    if n < int(0.05 * SR):
        return None
    t = np.arange(n) / SR
    z0 = np.sum(a[t0:t0 + n, 0] * np.exp(-2j * np.pi * f * t))
    z1 = np.sum(a[t0:t0 + n, 1] * np.exp(-2j * np.pi * f * t))
    if abs(z0) < 1e-9 or abs(z1) < 1e-9:
        return None
    seg = a[t0:t0 + n, 0] - np.mean(a[t0:t0 + n, 0])
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    i = int(np.argmin(np.abs(freqs - f)))
    med = float(np.median(spec[(freqs > f - 200) & (freqs < f + 200)]))
    ratio = float(spec[i] / max(med, 1e-9))
    return float(wrap(np.angle(z1) - np.angle(z0))), float(abs(z0)), ratio


def measure(k, d, tag, reps=REPS):
    phases, ratios, amps = [], [], []
    for r in range(reps):
        a = play_record(k, d, f"{tag}_{k}_{r}")
        out = phase_at(a, k * F0)
        if out is None:
            continue
        phases.append(out[0])
        amps.append(out[1])
        ratios.append(out[2])
    if not phases:
        return None
    circ = float(np.angle(np.mean(np.exp(1j * np.array(phases)))))
    return {"phase": circ, "ratio": float(np.median(ratios)),
            "amp": float(np.median(amps)), "std": float(np.std(phases)),
            "n": len(phases)}


def choose_k_analog(w, x, nc=81):
    ks = np.arange(1, min(N // 2, KMAX) + 1)
    grid = np.linspace(-1.0, 1.0, nc)
    dx = grid[1] - grid[0]
    best_k, best_h = int(ks[0]), float("inf")
    for k in ks:
        mu = np.cos(2.0 * np.pi * k * x / N)
        p = np.exp(-(grid[:, None] - mu[None, :]) ** 2 / (2.0 * SIGMA ** 2))
        p /= (SIGMA * math.sqrt(2.0 * math.pi))
        pc = (p * w[None, :]).sum(axis=1) * dx
        s = pc.sum()
        if s <= 0:
            continue
        pc /= s
        h = 0.0
        for i in range(nc):
            post = p[i] * w
            ss = post.sum()
            if ss > 1e-300:
                post = post / ss
                h += pc[i] * (-np.sum(post * np.log(post + 1e-300)))
        if h < best_h:
            best_h, best_k = h, int(k)
    return best_k


def fit_delay(ks, deltas):
    un = np.unwrap(np.array(deltas, float))
    A = np.vstack([np.array(ks, float), np.ones(len(ks))]).T
    slope, intercept = np.linalg.lstsq(A, un, rcond=None)[0]
    pred = A @ np.array([slope, intercept])
    ss_res = float(np.sum((un - pred) ** 2))
    ss_tot = float(np.sum((un - un.mean()) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    d_inf = -slope * N / (2.0 * math.pi)
    resid = float(np.std(un - pred))
    return d_inf, r2, resid, slope


def main():
    setup()
    print("=" * 100)
    print("E67  ANALOG ACZ AT N=256 ON THE E40 CHAIN (EVO4 -> HDA LINE-IN)")
    print("=" * 100)
    print(f"prereg {PREG.name}; N={N} d={D} f_k=k*{F0:.1f} Hz k=1..{N // 2}")

    kmax = N // 2
    ref, sec, ratios, amps = {}, {}, {}, {}
    print("\n[1] calibration: d=0 reference and d=23 secret, k=1..%d" % kmax)
    for k in range(1, kmax + 1):
        r = measure(k, 0, "ref")
        s = measure(k, D, "sec")
        if r is None or s is None:
            print(f"  k={k:>2}: no capture")
            continue
        ref[k] = r["phase"]
        sec[k] = s["phase"]
        ratios[k] = min(r["ratio"], s["ratio"])
        amps[k] = min(r["amp"], s["amp"])
        if k <= 8 or k % 16 == 0:
            print(f"  k={k:>2} f={k * F0:>5.0f} Hz  ref {r['phase']:+.3f}"
                  f"  sec {s['phase']:+.3f}  ratio {ratios[k]:.1f}"
                  f"  std {max(r['std'], s['std']):.3f}")

    ks = sorted(set(ref) & set(sec))
    if len(ks) < 8:
        print("\nFAIL  the loopback is dead: fewer than 8 usable tones.")
        print("      check the EVO4 -> HDA line-in cable, the capture source, and the")
        print("      EVO4 volume. no measurement was made beyond the calibration.")
        return 2

    usable = [k for k in ks if amps[k] > 0.1 * max(amps.values())]
    KMAX = max(usable)
    deltas = [wrap(sec[k] - ref[k]) for k in usable]
    d_inf, r2, resid, slope = fit_delay(usable, deltas)
    print(f"\n[2] phase fit over {len(usable)} usable k (amp > 0.1 max):"
          f" inferred d {d_inf:+.3f}, R2 {r2:.5f}, residual {resid:.4f} rad")
    print(f"    usable k (ratio > 10): {sum(1 for k in ks if ratios[k] > 10)}/{len(ks)}")

    # null: a second d=0 reference at k=1..8
    null_ks = [k for k in (1, 2, 3, 4, 5, 6, 7, 8) if k in ref]
    null_deltas = []
    for k in null_ks:
        r2m = measure(k, 0, "null")
        if r2m is not None:
            null_deltas.append(wrap(r2m["phase"] - ref[k]))
    null_d, null_r2, null_res, _ = (fit_delay(null_ks[:len(null_deltas)], null_deltas)
                                    if len(null_deltas) >= 4 else (float("nan"), 0.0, 0.0, 0.0))
    print(f"[3] null (d=0 vs d=0): inferred d {null_d:+.3f},"
          f" R2 {null_r2:.4f}, residual {null_res:.4f} rad")

    # drift: repeat the reference at k=1..4 at the end
    drift = []
    for k in (1, 2, 3, 4):
        if k in ref:
            rr = measure(k, 0, "drift")
            if rr is not None:
                drift.append(abs(wrap(rr["phase"] - ref[k])))
    drift_max = max(drift) if drift else float("nan")
    print(f"[4] reference drift at k=1..4: max {drift_max:.4f} rad")

    # ACZ: the analog posterior over d=1..N/2-1, measuring only the chosen k.
    x = np.arange(1, N // 2, dtype=float)
    w = np.full(x.size, 1.0 / x.size)
    trace = []
    az_d = None
    for q in range(1, 33):
        k = choose_k_analog(w, x)
        m = measure(k, D, f"acz_{q}")
        if m is None:
            continue
        c = math.cos(wrap(m["phase"] - ref[k]))
        w *= np.exp(-(c - np.cos(2.0 * math.pi * k * x / N)) ** 2 / (2.0 * SIGMA ** 2))
        w /= w.sum()
        az_d = int(x[int(np.argmax(w))])
        trace.append({"q": q, "k": k, "cos": c, "map": az_d,
                      "pmax": float(w.max())})
        if w.max() > 0.99:
            break
    az_q = len(trace)

    # orientation control: the upper-half secret must return the lower reflection.
    wo = np.full(x.size, 1.0 / x.size)
    otrace = []
    ori_map = None
    for q in range(1, 33):
        ko = choose_k_analog(wo, x)
        mo = measure(ko, ORI, f"ori_{q}")
        if mo is None:
            continue
        co = math.cos(wrap(mo["phase"] - ref[ko]))
        wo *= np.exp(-(co - np.cos(2.0 * math.pi * ko * x / N)) ** 2 / (2.0 * SIGMA ** 2))
        wo /= wo.sum()
        ori_map = int(x[int(np.argmax(wo))])
        otrace.append({"q": q, "k": ko, "cos": co, "map": ori_map,
                       "pmax": float(wo.max())})
        if wo.max() > 0.99:
            break
    ori_q = len(otrace)

    # scan: all k, the fixed score.
    cvec = np.array([math.cos(wrap(sec[k] - ref[k])) for k in ks])
    kvec = np.array(ks, dtype=float)
    score = cvec @ np.cos(2.0 * math.pi * np.outer(kvec, x) / N)
    scan_d = int(x[int(np.argmax(score))])

    print(f"[5] ACZ: map {az_d}, queries {az_q}, pmax {trace[-1]['pmax']:.4f}")
    print(f"[6] orientation: map {ori_map}, queries {ori_q}")
    print(f"[7] scan: map {scan_d}, queries {len(ks)}")

    checks = []
    checks.append(("the phase fit infers d=91 +- 1", abs(d_inf - D) <= 1.0))
    checks.append(("the phase fit R2 > 0.99", r2 > 0.99))
    checks.append(("the phase residual < 0.15 rad", resid < 0.15))
    checks.append(("the null infers d=0 +- 1", abs(null_d) <= 1.0))
    checks.append(("the reference drift < 0.15 rad", drift_max < 0.15))
    checks.append(("the ACZ recovers d=91", az_d == D))
    checks.append(("the ACZ uses <= 32 queries", az_q <= 32))
    checks.append(("the scan recovers d=91", scan_d == D))
    checks.append(("the orientation secret 165 returns 91", ori_map == D))
    checks.append(("the orientation secret does not return 165", ori_map != ORI))
    checks.append(("the ACZ query advantage is >= 4x", az_q <= len(ks) // 4))

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the E40 chain supplies the analog cosine at a chosen k; the delay")
        print("  fits; the ACZ and the scan recover the secret. N=64 is a feasibility")
        print("  test, not the asymptotic query advantage.")
    print("=" * 100)

    out = {"prereg": str(PREG), "N": N, "d": D, "f0": F0, "sr": SR,
           "fit_d": d_inf, "fit_r2": r2, "fit_residual": resid,
           "null_d": null_d, "drift_max": drift_max,
           "acz_d": az_d, "acz_queries": az_q, "acz_trace": trace,
           "scan_d": scan_d, "scan_queries": len(ks),
           "ori_map": ori_map, "ori_queries": ori_q, "ori_trace": otrace,
           "ratios": {str(k): ratios[k] for k in ks},
           "amps": {str(k): amps[k] for k in ks}, "usable_k": usable,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E67_audio_256.json").write_text(json.dumps(out, indent=2))
    print("wrote E67_audio_256.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
