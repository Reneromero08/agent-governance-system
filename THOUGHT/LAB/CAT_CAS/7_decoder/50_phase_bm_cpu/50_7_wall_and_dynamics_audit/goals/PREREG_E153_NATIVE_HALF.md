# PREREG E153 - native half hidden control on the Phenom

**Status:** the hardware run was launched on 2026-12-02 at 16:07 on `catcas-ts`
(Phenom II X6 1090T) after E152 was retired as a Wine compatibility footnote. This
prereg was written before the E153 analysis, not before the data capture. It is a
replication prereg, not a pre-data declaration. The run is `experiments/E153_run.txt`.

**Frame:** readout, OFF-FRAME. A physical replication of E152 on the native Phenom.

**Hypothesis:** if the bound half carrier is a property of the native Phenom and not of
the Wine lane, the native half hidden control should be live (>= 0.8) and the native
half candidate hidden gate should be live (>= 0.8). If the E152 Wine 0.965 was a
compatibility artifact, the native half hidden control should be at chance (<= 0.65).

**Predicted outcome:** the native half hidden control is the deciding measurement. The
half public and the half candidate search should stay at chance under either outcome.
The phase channel (E151) is already live and sender-owned. The exact order route remains
the QPE.

## The object

```text
source: chiral_pdn_half.rs, native Linux build with rustc -O
host:   catcas-ts, Phenom II X6 1090T, isolcpus 2-5
build:  rustc -O chiral_pdn_half.rs -o chiral_pdn_half_native
run:    ./chiral_pdn_half_native results_half_native half-only
modes:  public_half_chiral, public_half_shuffle_null, hidden_half_control
        candidate_search_half, candidate_search_half_hidden_control
n=8, 42 pairs per mode, sender/receiver pins 4/5
exact:  toy base 3 mod 256, r=64; pow and minimality
```

## Tests

```text
T1  the native half hidden control is live (>= 0.8).
T2  the native half public is at chance (<= 0.65).
T3  the native half shuffle is at chance (<= 0.65).
T4  the native half candidate search is at chance (<= 0.65).
T5  the native half candidate hidden gate is live (>= 0.8).
T6  the exact toy order check passes; the half carrier is not an order.
```

## Kill control

The native even hidden control is live on the same host (E144-E146:
`0.549/0.658/0.792`). If the half hidden control is null while the even control is
live, the half carrier is not established natively. The public half and the shuffle
are the nulls; the candidate hidden gate is the second liveness check.

## What would change the reading

A native half hidden control at `>= 0.8` would restore the bound half carrier as a
native result and show the E152 Wine lane was compatible. A native half hidden control
at `<= 0.65` would withdraw the bound half carrier as a native claim and mark E152 as a
compatibility artifact. No outcome is an order-finding or RSA result.
