# REPORT E234 - the gate-level QROM multiplier at k=4

**Frame:** readout

**OFF-FRAME:** a small circuit simulation and a cost table. No break.

## Results

`experiments/E234_qrom_traj.py` uses a 16-entry QROM per 4-bit window (16*4 CCX decoder,
16*n CNOT load) and a 2m CCX conditional add, with the verified lazy reduction.

```text
n=16  36 steps  exact True  CCX 37656   CNOT 80064
n=32  60 steps  exact True  CCX 154140  CNOT 412260
```

The final values match big integers.

## n=2048, k=4

```text
CCX   1.319e10   0.44x Design A   fits
CNOT  1.035e11
price w=0.01   1.423e10   0.47x A
price w=0.10   2.354e10   0.78x A
price w=1.00   1.167e11   3.89x A
```

The CCX budget is met with margin. The CNOT load decides the final answer: at a CNOT weight of
0.1 or below the machine fits; at full weight it does not.

Time at d=29, 1 us per cycle:

```text
serial CNOT load   34.7 days
2048-way parallel    0.02 days (about 25 minutes)
```

The 13.14M physical qubits provide the parallelism; the serial load is the worst case.

## Machine re-price

The 6155-logical ledger (19.74M physical, 86.4h) stands at CNOT weight <= 0.1. The k=4 QROM is
the best point so far: 0.44x CCX, 0.78x with the load at 0.1.

## Next step

carrier: phase_cavity
geometry: the surface-code CNOT schedule for the k=4 QROM load, then the gate-level machine
with the verified lazy reduction and dirty adder
tape-native loop: load the window entry, add without reduction, restore the tape
repro: python3 experiments/E234_qrom_traj.py
hardware dependency: none for the price; the machine is required for RSA-scale sampling
