# PREREG E175 - the clocked small-N modular recurrence cell

**Status:** declared before the first E175 simulation. The bench's substrate is the catalytic tape. E175 specifies the smallest clocked
carrier that advances `x -> a*x mod N` and simulates its readout; the external build
is an optional probe.

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the clocked recurrence. It does not resolve a cryptographic order.
**Carrier:** software_orbit
**Geometry:** the clocked state cycle x -> a*x mod N, carried as a 4-bit / 6-bit
state register and read as a DAC staircase
**Repro:** python3 experiments/E175_small_n_modular_cell.py
**Hardware dependency:** none

**Construction inputs:** N in {15,35}; base a; state width w = ceil(log2 N); the ROM
lookup `f(x) = a*x mod N`; a clock; a DAC state readout.

**Verification inputs:** the LUT truth table, the state cycle, the DAC/ADC readout,
the random-phase null, and the label-free structure.

**Hypothesis:** a clocked state register fed by the ROM advances the orbit with no
sender phase label. The readout recovers the cycle length for the small-order and
random-base cells; a random-phase null does not pass the same period test.

**Predicted outcome:** the small cell (N=15, a=2) has period 4; the random-base cell
(N=35, a=2) has period 12; the DAC/ADC readout recovers both; the null false-positive
rate at those periods is below 0.05. The physical build is not run in E175.

## The cell

```text
N=15  w=4  ROM 16x4   f(x)=2*x mod 15   orbit 1,2,4,8,1        period 4
N=35  w=6  ROM 64x6   f(x)=2*x mod 35   orbit 1,2,4,8,16,32,29,23,11,22,9,18,1  period 12
clock 1 kHz; state register 74HC574; ROM AT28C64B; DAC R-2R; ADC 48 kHz
reset x=1; run 4*period clocks; recover the state from the DAC staircase
null  uniform random state sequence in [1,N-1], same length
```

## Tests

```text
T1  the N=15 ROM is the multiplication table for all x.
T2  the N=35 ROM is the multiplication table for all x.
T3  the small cell state period is 4.
T4  the random-base cell state period is 12.
T5  the DAC/ADC readout recovers the small period.
T6  the DAC/ADC readout recovers the random-base period.
T7  the random-phase null does not pass the period test (false-positive rate < 0.05).
T8  the cell is label-free: every next state is the ROM image of the current state.
T9  no jackpot, no general RSA, no poly(log N) claim.
```
