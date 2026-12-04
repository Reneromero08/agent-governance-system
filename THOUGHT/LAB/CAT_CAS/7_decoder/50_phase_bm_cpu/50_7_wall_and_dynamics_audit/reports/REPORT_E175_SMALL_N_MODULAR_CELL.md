# E175 - the clocked small-N modular recurrence cell

**Prereg:** `goals/PREREG_E175_SMALL_N_MODULAR_CELL.md`
**Code:** `experiments/E175_small_n_modular_cell.py`
**Run:** `experiments/E175_run.txt`
**Data:** `experiments/E175_small_n_modular_cell.json`
**Spec:** `goals/CELL_SPEC_SMALL_N_MODULAR.md`

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the clocked recurrence. It does not resolve a cryptographic order.

---

> **Correction (carrier rule):** this cell is a carrier probe, not the programme.
> The substrate is the catalytic tape. The tape-native orbit line is E156; the
> random-base phase source is the open problem.

## 1. Why this run exists

The arithmetic locus note records that no experiment advances `x -> a*x mod N` in the
carrier. E175 specifies the smallest cell that does: a state register, a ROM
multiplication table, a clock, and a DAC. This run simulates the cell and its readout
before any parts are bought.

## 2. The cell

```text
N=15  w=4  a=2   orbit 1,2,4,8,1                           period 4
N=35  w=6  a=2   orbit 1,2,4,8,16,32,29,23,11,22,9,18,1   period 12
clock 1 kHz; ROM f(x)=a*x mod N; DAC staircase; ADC 48 kHz
```

The next state is the ROM image of the current state. There is no sender phase label:
the phase is the register value, advanced by the clock.

## 3. The simulation

```text
small   N=15 a=2  orbit [1, 2, 4, 8]  period 4
random  N=35 a=2  orbit [1, 2, 4, 8, 16, 32, 29, 23, 11, 22, 9, 18]  period 12

readout small   period 4  exact True
readout random  period 12 exact True

null false-positive rate at periods 4/12: 0/200 = 0.000
label-free recurrence: True

checks 9/9
```

The DAC/ADC model adds 0.2 percent noise and 12-bit quantization; the state is
recovered exactly. The random-phase null never passes the three-cycle period test.

## 4. What it means

The cell design is verified in simulation: a clocked register plus the multiplication
table generates the orbit, and the carrier readout recovers the period without being
told it. That is the property the audio and PDN carriers never had; they read phases
the sender set.

The cell is still small. N=35 has group order 12; the largest orbit is 12 steps. The
simulation is not a hardware result and not an RSA result.

Verdict: `SMALL_N_MODULAR_CELL_SIMULATED`.

## 5. The carrier status

This cell is an optional carrier probe, not the programme. The substrate is the
catalytic tape. The spec is `goals/CELL_SPEC_SMALL_N_MODULAR.md`; the external build is
corroboration and is not required for a tape-native result.

```text
primary route   the tape-native orbit line, E156
this cell       optional external probe
```

## 6. The wall

```text
1  the cell advances x -> a*x mod N physically in the design.
2  the readout recovers the period without a sender phase label.
3  the null does not pass the period test.
4  the cell is small; the group order is 12.
5  the external build is optional; the tape-native loop is the next step.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit as a reversible program on a dirty tape
tape-native loop: borrow -> disturb -> extract the period -> uncompute -> SHA verify
repro: python3 experiments/E156_compressed_orbit_qpe.py
hardware dependency: none
```
