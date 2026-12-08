# E153 - native half hidden control on the Phenom

**Prereg:** `goals/PREREG_E153_NATIVE_HALF.md`
**Code:** `experiments/E153_native_half.py`; hardware `rust_baremetal/chiral_pdn_half.rs`
**Run:** `experiments/E153_run.txt`; data `experiments/E153_native_half.json`
**Hardware:** `rust_baremetal/results_half_native/`

**Frame:** readout, OFF-FRAME. A physical replication of E152 on the native Phenom.

> **Provenance:** E153 replaces the retired E152 Wine lane with a native Linux run of
> the same Rust harness. The source is `chiral_pdn_half.rs`, compiled with
> `rustc -O` on `catcas-ts` (Phenom II X6 1090T) and run with `half-only`. The
> source and binary hashes are in the JSON. No Wine, QEMU, or PE target is used.

---

## 1. Why this run exists

E152 measured a live half hidden control (`0.965`) and candidate hidden gate (`0.938`)
on a Windows-target PE under Wine on the Ryzen. That result was the only bound half
carrier evidence in the record, and it was not native. E153 asks the direct question
on the native Phenom: does the same half hidden control reproduce?

The native E147 half public was already null (`0.512`), but E147 did not run a bound
half hidden control. E153 supplies that control.

## 2. The measurement

Same Rust source as E152, native Linux build on the Phenom, `half-only`, n=8, 42
pairs per mode:

```text
public_half_chiral        auc 0.646 / null95 0.675   no crossing
public_half_shuffle_null  auc 0.681 / null95 0.698   no crossing
hidden_half_control       auc 0.611 / null95 0.679   NOT LIVE
candidate_search_half     auc 0.439 / null95 0.571   no crossing
candidate_search_half_hidden_control
                          auc 0.406 / null95 0.580   GATE NOT LIVE
fold 1.000, pins true/true
```

The detector is live on the same host: the C half harness preflight before the run
was `drive=0.147266 no_send=0.027212 ratio=5.4 live=YES`, and the native even hidden
controls are E144-E146 (`0.549/0.658/0.792`).

The declared checks are 3/6. C1 and C5 fail: the native half is not live. C3 also fails
because the shuffle AUC `0.681` exceeds the prereg's fixed `0.65` chance threshold. The
shuffle is below its own null95 (`0.698`), so C3 is a threshold artifact, not a signal;
the negative reading rests on C1/C5, not on C3.

## 3. What it means

The native half hidden control is **not live**: `0.611` against a `0.679` null. The
candidate hidden gate is also not live (`0.406` against `0.580`). The Wine result does
not reproduce on the native Phenom.

This withdraws the claim "the half carrier is live when the orientation is bound" as a
native claim. The native half public was already null (E147 `0.512`), and E153 shows the
bound half control is null too. The E152 Wine `0.965` is a compatibility artifact: it
belongs to the retired Wine lane, not to the native carrier. The phase channel (E151)
remains live and sender-owned.

The wall is still the public tape: the public half is at chance and the candidate search
does not bind. The difference is that the carrier side is now narrower: native phase is
live, native half is not established.

## 4. The exact order check

The exact toy order `3 mod 256` has `r=64` and passes; the half control is not an order.
The exact order route remains the O(N) QPE (E116).

## 5. The wall

```text
1  the native half hidden control is 0.611 / null 0.679: NOT LIVE.
2  the native half candidate hidden gate is 0.406 / null 0.580: NOT LIVE.
3  the native half public is 0.646 / null 0.675; the shuffle 0.681 / 0.698: chance.
4  the E152 Wine 0.965 does not reproduce natively; it is a compatibility artifact.
5  the native phase channel is live and sender-owned (E151).
6  the public tape has no orientation; the wall is the tape.
7  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
