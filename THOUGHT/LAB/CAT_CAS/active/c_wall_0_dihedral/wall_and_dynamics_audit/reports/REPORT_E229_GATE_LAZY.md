# REPORT E229 - the gate-level lazy reduction

**Frame:** readout

**OFF-FRAME:** a bit-level reversible circuit test and CCX count. No break.

## The circuit

`experiments/E229_lazy_gate.py` implements the reduction on the `n+b` accumulator and `n+b`
scratch. For `j=b-1..0`, `C = N << j`:

```text
SCRATCH = ACC; SCRATCH -= C (Cuccaro, cin=1); ge = carry
swap ACC and SCRATCH on ge (Fredkin)
SCRATCH -= ACC (Cuccaro on ~ACC, cin=1)
D = ge ? -C : C; SCRATCH += D (Cuccaro)
quotient bit j = ge
```

After the loop `ACC = ACC0 mod N`, `SCRATCH = 0`, and the quotient bits are the binary
quotient.

## Results

```text
n=8  N=13 b=3  exhaustive 104/104  scratch restored
n=2048 b=9     8/8 random         scratch restored
CCX 148059, CNOT 277695 per reduction, 0.2 s
```

The bit-level circuit is exact at full size with the workspace restored. This is not a model.

## Budget

The reduction adds `2 * 3084 * 148059 = 9.13e8` CCX to the trajectory:

```text
clean lazy trajectory   1.16e10 Toffolis   0.39x Design A   fits
dirty-corrected         2.72e10 Toffolis   0.91x Design A   fits
```

Both stay under Design A, the dirty variant with about 9 percent margin.

## Next step

carrier: phase_cavity
geometry: the verified lazy reduction and dirty-independent adder on the 6155-logical scratch
layout, with the bit-level 3084-step trajectory and the n=2048 short-DLP sampling
tape-native loop: accumulate, reduce, sample `(j,k)`, recover the short logarithm, restore
repro: python3 experiments/E229_lazy_gate.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
