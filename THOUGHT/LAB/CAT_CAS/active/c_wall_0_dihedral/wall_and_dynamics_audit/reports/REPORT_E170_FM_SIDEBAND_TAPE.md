# E170 - the two-level FM sideband tape

**Prereg:** `goals/PREREG_E170_FM_SIDEBAND_TAPE.md`
**Code:** `experiments/E170_fm_sideband_tape.py`
**Run:** `experiments/E170_run.txt`
**Data:** `experiments/E170_fm_sideband_tape.json`

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the sideband fold.

---

## 1. Why this run exists

E169 passed the flat-read gate with a single 500 Hz tone per capture. E170 nests one
level: a 500 Hz carrier with a 25 Hz phase modulation (`beta=1`). The sidebands at
475/525 Hz carry the data phase. The sideband pair reads the phase modulo pi.

## 2. The measurement

```text
zero FM tone live=True

mode     read_err   restore_err
small    0.0852     0.1044
large    0.0354     0.0249
null     0.0446     0.0382

checks   9/9
```

The sideband read errors are 0.035-0.085 rad; the restoration residuals are
0.025-0.104 rad. The folded small-order, random-base, and random null patterns all
pass the 0.2 rad gate.

The sideband pair has a pi ambiguity: it reads the data phase modulo pi. That is the
two-level fold, not an error. The patterns are folded before the read.

## 3. Checks

```text
PASS  the zero FM tone is detected
PASS  small: sideband read error < 0.2 rad
PASS  small: restoration residual < 0.2 rad
PASS  large: sideband read error < 0.2 rad
PASS  large: restoration residual < 0.2 rad
PASS  null: sideband read error < 0.2 rad
PASS  null: restoration residual < 0.2 rad
PASS  the three read errors agree within 0.1 rad
PASS  no jackpot, no general RSA, no poly(log N) claim
```

Verdict: `FM_SIDEBAND_TAPE_FLAT_READ`.

## 4. What it means

The two-level FM carrier reads the supplied phase vector modulo pi. The small-order
control, random-base target, and random-phase null all read and restore below the gate.
The carrier is faithful; the arithmetic pattern is supplied, not computed.

The pi fold is the first sideband-level invariant. The next level is the second
sideband pair (450/550 Hz), which reads `2*phi` modulo pi, or the carrier phase to
resolve the fold. That is the recursive FM/sheaf layer.

## 5. The wall

```text
1  the flat-read gate passes at 0.035-0.085 rad.
2  the FM sideband carrier reads the folded phase vector.
3  the pi fold is the two-level invariant.
4  the random-base target and random null both read; the carrier is faithful.
5  no order is computed; the patterns are supplied.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
