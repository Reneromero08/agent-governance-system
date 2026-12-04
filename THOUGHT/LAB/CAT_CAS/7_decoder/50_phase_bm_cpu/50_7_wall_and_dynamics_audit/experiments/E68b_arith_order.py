"""E68b: the arithmetic-to-phase map with the standard order post-processing.

FRAME: bridge

CONSTRUCTION INPUTS: the sequence s_x = a^x mod N, the I/Q grating
I_x = cos(2 pi s_x/N), Q_x = sin(2 pi s_x/N), and the length M.

VERIFICATION INPUTS: the recovered r from the complex FFT and continued fraction, the
factors from r, the real-only vs I/Q sign, the shuffled null, and the length scaling.

PREREG: goals/PREREG_E68B_ARITH_PHASE_ORDER.md, declared before the E68b tones.

The builder uses pow(a, x, N) only; r is read from the FFT peak and the continued
fraction, not computed classically. The real-only FFT has +- peaks; the I/Q FFT has one,
so the quadrature reads the sign. The length is measured against r.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E68B_ARITH_PHASE_ORDER.md"
WORK = Path("/tmp/opencode/e68_arith")
SR = 48000
PLAY = "hw:1,0"
CAP = "hw:2,0"
CASES = ((15, 2), (21, 2), (35, 2), (77, 2))


def order(a, n):
    x = a % n
    k = 1
    while x != 1:
        x = (x * a) % n
        k += 1
    return k


def grating(a, n, m):
    s = np.array([pow(a, x, n) for x in range(m)], dtype=np.int64)
    ph = 2.0 * np.pi * s / n
    return np.cos(ph), np.sin(ph), s


def recover(i, q, n):
    m = len(i)
    z = i + 1j * q
    spec = np.fft.fft(z)
    j = int(np.argmax(np.abs(spec[1:m // 2 + 1]))) + 1
    r = Fraction(j, m).limit_denominator(n).denominator
    return r, j, spec


def recover_order(i, q, n, a, k=16):
    m = len(i)
    spec = np.fft.fft(i + 1j * q)
    mags = np.abs(spec[1:m // 2 + 1])
    idx = np.argsort(mags)[::-1][:k] + 1
    for j in idx:
        d = Fraction(int(j), m).limit_denominator(n).denominator
        if pow(a, d, n) == 1:
            return d, int(j)
    return 0, int(idx[0])


def simulated():
    print("\n[1] simulated map")
    print(f"{'N':>4} {'a':>2} {'r':>3} {'m':>2} {'M':>5} {'j':>5} {'r_hat':>6}"
          f" {'ok':>4} {'real -':>7} {'IQ img':>7}")
    rows, checks = [], []
    rng = np.random.default_rng(20261205)
    for n, a in CASES:
        r_true = order(a, n)
        for mfac in (1, 2, 4, 8):
            m = mfac * r_true
            i, q, s = grating(a, n, m)
            r0, j0, spec = recover(i, q, n)
            r_hat, j = recover_order(i, q, n, a)
            real = np.abs(np.fft.fft(i))
            real_neg = real[m - j] / max(real[j], 1e-9)
            iq_img = np.abs(spec[m - j]) / max(np.abs(spec[j]), 1e-9)
            print(f"{n:>4} {a:>2} {r_true:>3} {mfac:>2} {m:>5} {j:>5}"
                  f" {r_hat:>6} {str(r_hat == r_true):>4} {real_neg:>7.3f}"
                  f" {iq_img:>7.4f}")
            rows.append({"N": n, "a": a, "r": r_true, "m": mfac, "M": m,
                         "j": j, "r0": r0, "r_hat": r_hat, "ok": r_hat == r_true,
                         "real_neg": float(real_neg), "iq_img": float(iq_img)})
            checks.append((f"N={n} m={mfac}: the CF recovers r", r_hat == r_true))

        # S2: the truncated length must fail.
        m_half = max(2, r_true // 2)
        i, q, _ = grating(a, n, m_half)
        r_hat, j = recover_order(i, q, n, a)
        checks.append((f"N={n}: the truncated M=r/2 does not recover r",
                       r_hat != r_true))

        # S4: the shuffled null must fail.
        i, q, _ = grating(a, n, 8 * r_true)
        _, _, s = grating(a, n, 8 * r_true)
        sh = rng.permutation(s)
        ph = 2.0 * np.pi * sh / n
        i2, q2 = np.cos(ph), np.sin(ph)
        r_hat2, _, _ = recover(i2, q2, n)
        checks.append((f"N={n}: the shuffled null CF denominator is not r",
                       r_hat2 != r_true))

        # S5: the factors from r.
        if r_true % 2 == 0:
            p = math.gcd(pow(a, r_true // 2, n) - 1, n)
            qf = math.gcd(pow(a, r_true // 2, n) + 1, n)
            checks.append((f"N={n}: r gives the factors", p * qf == n and p > 1 and qf > 1))
    return rows, checks


def setup():
    WORK.mkdir(parents=True, exist_ok=True)
    for cmd in (["amixer", "-c", "1", "cset", "numid=4", "128,128,0,0"],
                ["amixer", "-c", "2", "cset", "Capture,0", "46"],
                ["amixer", "-c", "2", "cset", "Input Source,0", "Line"]):
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make_wav(i, q, path):
    n = len(i)
    reps = max(1, int(1.0 * SR / n))
    block = np.stack([i, q, np.zeros(n), np.zeros(n)], axis=1)
    sig = np.tile(block, (reps, 1))
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(4)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def play_capture(wav, cap):
    ap = subprocess.Popen(["aplay", "-D", PLAY, str(wav)],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.1)
    r = subprocess.run(["arecord", "-D", CAP, "-f", "S16_LE", "-r", str(SR),
                        "-c", "2", "-d", "1", str(cap)],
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


def analyse(cap, n, a=None):
    if cap is None:
        return None
    m = len(cap)
    seg = cap[m // 4: 3 * m // 4]
    i = seg[:, 0]
    q = seg[:, 1]
    z = i + 1j * q
    spec = np.fft.fft(z)
    mm = len(z)
    j = int(np.argmax(np.abs(spec[1:mm // 2]))) + 1
    r_cf = Fraction(j, mm).limit_denominator(n).denominator
    r_hat = r_cf
    if a is not None:
        r_hat, _ = recover_order(i, q, n, a)
    real = np.abs(np.fft.fft(i))
    real_neg = real[mm - j] / max(real[j], 1e-9)
    peak = float(np.abs(spec[j]))
    image = float(np.abs(spec[mm - j]))
    med = float(np.median(np.abs(spec[1:mm // 2])))
    return {"j": j, "r_cf": r_cf, "r_hat": r_hat, "f": j * SR / mm, "real_neg": float(real_neg),
            "peak": peak, "image": image, "image_db": 20 * math.log10(max(peak, 1e-9) / max(image, 1e-9)),
            "peak_ratio": peak / max(med, 1e-9)}


def physical():
    print("\n[2] physical I/Q at N=15, a=2, r=4")
    setup()
    n, a = 15, 2
    r_true = order(a, n)
    i, q, s = grating(a, n, 4 * r_true)
    wav = WORK / "iq.wav"
    make_wav(i, q, wav)
    cap = play_capture(wav, WORK / "cap_iq.wav")
    res = analyse(cap, n, a)
    print(f"  I/Q: {res}")
    rows, checks = [], []

    sh = np.random.default_rng(20261205).permutation(s)
    ph = 2.0 * np.pi * sh / n
    wav2 = WORK / "iq_null.wav"
    make_wav(np.cos(ph), np.sin(ph), wav2)
    cap2 = play_capture(wav2, WORK / "cap_null.wav")
    res2 = analyse(cap2, n)
    print(f"  null: {res2}")

    checks.append(("the physical I/Q recovers r=4", res is not None and res["r_hat"] == 4))
    checks.append(("the physical peak is at 12 kHz", res is not None and abs(res["f"] - 12000) < 50))
    checks.append(("the real-only FFT has the negative peak", res is not None and res["real_neg"] > 0.5))
    checks.append(("the I/Q image rejection is > 6 dB", res is not None and res["image_db"] > 6))
    checks.append(("the physical null CF denominator is not 4", res2 is not None and res2["r_cf"] != 4))
    checks.append(("the physical null peak is not 12 kHz", res2 is not None and abs(res2["f"] - 12000) > 100))
    return rows, checks, res, res2


def main():
    print("=" * 100)
    print("E68b  ARITHMETIC-TO-PHASE + ORDER CHECK FOR ORDER FINDING")
    print("=" * 100)
    print(f"prereg {PREG.name}; the builder uses pow(a,x,N); r is read from the FFT/CF")
    rows, checks = simulated()
    prows, pchecks, pres, pnull = physical()
    checks.extend(pchecks)

    failed = [n for n, ok in checks if not ok]
    print("\n" + "=" * 100)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for n in failed:
            print(f"  - {n}")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the arithmetic-to-phase map works; the quadrature reads the sign;")
        print("  the length is r, not poly(log N).")
    print("=" * 100)

    out = {"prereg": str(PREG), "simulated": rows, "physical": pres,
           "physical_null": pnull,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed}
    (HERE / "E68b_arith_order.json").write_text(json.dumps(out, indent=2))
    print("wrote E68b_arith_order.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
