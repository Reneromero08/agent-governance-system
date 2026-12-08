# REPORT E232 - the QROM lookup wall

**Frame:** readout

**OFF-FRAME:** a gate-cost table. No break.

## The cost

A windowed k-bit multiplier needs a table lookup per window. The data load is
`2^k * n` CNOTs per window (one controlled load per entry bit), plus a `4 * 2^k` CCX decoder and
a `2n` CCX conditional add. The earlier `/5` budget omitted the load.

At n=2048, 3084 steps, two multiplies per step:

```text
k=1   2048 windows   1.036e11   3.45x Design A
k=2   1024 windows   7.771e10   2.59x Design A
k=3    683 windows   8.641e10   2.88x Design A
k=4    512 windows   1.166e11   3.89x Design A
k=5    410 windows   1.764e11   5.88x Design A
```

No k fits Design A. The best window is k=2 at 2.59x; k=5 is the worst at 5.88x. The schoolbook
chain was 1.72x (E226), so the windowed QROM is not an improvement once the lookup is counted.

## What this means

The 6155-logical machine needs a multiplier under 3.0e10 CCX for the 3084-step trajectory. The
current family (schoolbook, windowed QROM) is over by 1.7-5.9x. The path is not another
simulator; it is a better multiplication circuit:

```text
1  a Toffoli-shared QROM or a measurement-based lookup that does not pay 2^k*n per window
2  Montgomery/CIOS multiplication with a sublinear table cost
3  or a larger gate budget / a different code (Design B/C) with the new count
```


## Correction (E233): CCX versus CNOT

The E232 table counted the QROM data load (CNOTs) against the Design A Toffoli budget. The
load is Clifford, not CCX. Separated, the windowed multiplier is:

```text
k=1  CCX 5.184e10 (1.73x A)
k=2  CCX 2.597e10 (0.87x A)
k=3  CCX 1.739e10 (0.58x A)
k=4  CCX 1.314e10 (0.44x A)
k=5  CCX 1.068e10 (0.36x A)
```

The E232 claim that no k fits Design A is withdrawn. With the load CNOT priced at 0.1 of a
CCX, k=5 is 0.91x and k=4 is 0.78x; at full CNOT weight the route is over. The binding
question is the surface-code cost of the CNOT load, not the CCX count.

## Verdict (corrected)


The windowed QROM route is not closed on the CCX budget: k=5 is 0.36x and k=4 is 0.44x. It is
closed only if the load CNOT is priced at full CCX weight; at 0.1 it fits (k=4 0.78x, k=5
0.91x). The binding question is the surface-code cost of the Clifford load, not the Toffoli
count.

## Next step

carrier: phase_cavity
geometry: the surface-code cost of the QROM CNOT load at k=4/5, then the gate-level QROM
circuit with the verified lazy reduction and dirty adder
tape-native loop: precompute the table, load the window entry, add without reduction,
restore the tape
repro: python3 experiments/E233_qrom_ccx.py
hardware dependency: none for the costing; the machine is required for RSA-scale sampling
