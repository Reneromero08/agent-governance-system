# E152 - the Wine compatibility half-carrier (retired lane)

> **Provenance (2026-12-02):** this is a Windows-target PE run under Wine on Linux.
> It is a compatibility footnote, not a native result and not the carrier. The native
> carrier is the Phenom (E144-E151, E153). Do not use this report to justify a
> Windows/Wine/QEMU layer.
>
> **Later (E153):** the native half hidden control on the Phenom is `0.611 / null
> 0.679` (NOT LIVE), candidate hidden `0.406 / null 0.580` (NOT LIVE). The E152 Wine
> `0.965` did not reproduce natively. This report is a compatibility record, not
> evidence for a native half carrier.

**Prereg:** `goals/PREREG_E152_WINE_HALF.md`
**Code:** `experiments/E152_wine_half.py`
**Run:** `experiments/E152_verify.txt`
**Data:** `experiments/E152_wine_half.json`; hardware `results_even_wine`, `results_half_wine`

**Frame:** readout, OFF-FRAME. A compatibility carrier test on the retired Wine lane;
not the native carrier.

---

## 1. What happened

The stale shell was the Wine even-control run launched before the Phenom was connected.
It had a 0-byte pipe and a hung `tee`/`wineserver`; I killed those. The run's JSONs were
already complete, and they show the Windows-target PE under Wine is **live** for the even
hidden channel on the Ryzen, unlike the Ryzen Linux port (E140 dead). The Phenom Linux
port is the native carrier. I then ran the half-carrier under the same Wine lane. This is
a compatibility result, not a native one; the native half hidden control is E153.

## 2. The measurement

```text
even Wine   hidden n=8 0.911  n=10 0.928   (null 0.679/0.691)   LIVE
even Wine   public n=8 0.596  n=10 0.613   (null 0.677/0.701)   no crossing
half Wine   hidden n=8 0.965               (null 0.683)         LIVE
half Wine   public n=8 0.600               (null 0.679)         no crossing
half Wine   shuffle n=8 0.609              (null 0.684)         no crossing
half Wine   candidate search n=8 0.520     (null 0.591)         no crossing
half Wine   candidate hidden n=8 0.938     (null 0.570)         LIVE
fold magnitude 1.000, pins true/true
```

Checks 6/6:

```text
PASS C1 the Wine even hidden control is live (both n >= 0.8)
PASS C2 the Wine half hidden control is live (>= 0.8)
PASS C3 the Wine half public is at chance (<= 0.65)
PASS C4 the Wine half candidate search is at chance (<= 0.65)
PASS C5 the Wine half candidate hidden gate is live (>= 0.8)
PASS C6 the exact toy order check passes; the half carrier is not an order
```

Verdict: `WINE_HALF_CARRIER_LIVE__PUBLIC_NULL` (compatibility only; not a native result).

## 3. What it means

Under Wine, the half-frequency carrier is a **live encoding**. The hidden half control is
`0.965` (higher than the even hidden `0.911/0.928`), and the half candidate hidden gate
is `0.938`. E139's "half carrier not live" was a dead-Ryzen-port artifact; the native
carrier was never dead. The E139 record already withdrew that reading; E152 resolves it
positively for the Wine lane. The native half hidden control is E153 on the Phenom; do
not cite E152 as a native result.

But the public half is `0.600` (null `0.679`) and the half candidate search is `0.520`
(null `0.591`). The half carrier transmits a bound orientation (hidden), not the public
one. The public tape still carries no orientation; the wall is the tape, not the carrier.

## 4. The exact order check

The toy order check passes (`3^64 = 1 mod 256`, `3^32 = 129`), but the half carrier is an
orientation bit, not an order. The exact order route remains the QPE (E116, `O(N)`).

## 5. The wall

```text
1  the Wine compatibility lane is live for the even hidden control (0.911/0.928).
2  under Wine, the half hidden control is 0.965 and the candidate hidden 0.938.
3  the half public is 0.600 and the half candidate search 0.520: chance.
4  the native carrier is the Phenom (E144-E151, E153); E152 is not native.
5  the public tape has no orientation; the wall is the tape, not the carrier.
6  the exact toy order passes; the half bit is not an order; the exact route is the O(N) QPE.
7  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
