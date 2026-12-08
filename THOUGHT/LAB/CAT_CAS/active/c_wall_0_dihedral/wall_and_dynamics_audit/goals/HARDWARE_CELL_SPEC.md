# Hardware cell spec: a physical phase substrate for the join

> **Superseded (direction lock):** the primary hardware is the QEMU stack
> (`DIRECTION_LOCK.md`). This physical cell is an optional probe.

- **Date:** 2026-12-01
- **Status:** SPECIFIED, NOT RUN. The bench has no coupled-oscillator substrate.
- **Authority:** the `INSTANCE` horn of E36, and Task 2 of the mission.
- **Ceiling:** L5 candidate carrier. Nothing crosses Wall A. The winding is a function
  of the public graph, so this cell tests the **carrier**, not `d`.

---

## 1. What the cell tests

E36 measured an instance-induced suppression `S = rate_null - rate_instance` on a
simulated Kuramoto network:

```text
S_ring(0.6)     0.1910
S_rand2reg(0.6) 0.0882
difference      0.1028, CIs disjoint
```

The hardware cell asks whether that statistic survives on a **physical** network of
coupled oscillators whose energy is the same public constraint graph. It does not ask
for `d`. It asks whether the phase carrier is physical, which is the thing the stand-in
cannot establish.

## 2. The physical model

`N` phase oscillators with phases `phi_i`, coupling matrix `J` (the public instance):

```text
energy      E = - sum_{i<j} J_ij cos(phi_i - phi_j)
dynamics    dphi_i/dt = omega_i + K sum_j J_ij sin(phi_j - phi_i) + noise
readout     winding of psi(t) = mean(phi_even) - mean(phi_odd)
```

The energy is the Ising energy with continuous spins. The state is the phase vector.
The readout is the same two-estimator winding used in E27-E36.

## 3. The instance and the cells

```text
N             8, ring topology
groups        even/odd, detuned by +/- delta
cells         fm, one antiferromagnetic bond, random 2-regular, null J = 0
resets        20 per cell
```

`N = 8` is the minimum that gives a ring with two groups and a measurable relative
phase. It is smaller than the simulated `L = 80`, so the cell is a carrier test, not a
replication of the E36 numbers.

## 4. Why a digital Ising machine is not the cell

A digital sampler returns spins, not phases. E35 Cell A showed that the spin trajectory
has amplitude and no carrier: fm acceptance 21 per cent, null `|z| 0.023`, schedule
spread 0.203 turns. A D-Wave, an FPGA annealer, or thrml on a faster machine would
reproduce that. It is class (a) of the no-go.

The cell requires **continuous phase dynamics** and a phase readout. That is the whole
point of the hardware.

## 5. Minimum hardware requirement

```text
1  eight phase oscillators, 1-5 kHz, so the EVO4 gives >= 10 samples per period
2  two programmable couplings per oscillator (the ring), sign and strength
3  a common reset that returns all phases to a reference
4  phase readout of all eight, multiplexed into the EVO4's four capture channels
5  a microcontroller for the digital pots, the mux select, and the reset line
6  the EVO4 as DAC and the HDA line-in as ADC on this bench (E40: EVO4 input 12.5x,
   HDA 923-1347x). the EVO4 input is the ADC only with a loopback cable.
```

Block diagram:

```text
 8 oscillators -- coupling network (OTA + digital pot) -- 8:1 mux -- ADC (HDA line-in)
        |                    ^                                  |
        +-- common reset ----+                                  |
                             +---- RP2040/Arduino ---- SPI pots, mux, reset
                                        ^
                                   EVO4 out (reference / trigger)
```

### Bill of materials, minimum build

```text
 4x  TL072 dual op-amp          Wien-bridge oscillators (8 channels)
 4x  LM13700 dual OTA           linear coupling, transconductance set by current
 8x  MCP41010 digital pot       coupling strength, SPI
 2x  CD4053 analog switch       coupling sign
 1x  CD4051 8:1 mux             phase readout into one EVO4 input
 1x  RP2040 or Arduino Nano     SPI, mux select, reset
 1x  12 V split supply, passives, breadboard or PCB
```

Approximate parts cost `$100-200`, plus the EVO4 that is already on the bench.
A four-quadrant multiplier version (AD633) is simpler to wire and costs more per channel.

## 6. Protocol

```text
1  load J (public) into the pots; digest the J array
2  reset all phases; release
3  capture 2 s at 48 kHz, four channels, two mux banks
4  recover the eight phases per sample; compute psi(t)
5  estimator A: unwrap of psi; estimator C: signed zero crossings
6  accept if |A - C| < 0.5 turns and the phase margin > 0.5 rad
7  repeat for the null, the label control, and the schedule control
```

## 7. Killing controls

```text
null          J = 0, same reset schedule, same capture. S must vanish.
label ctl     the two ground states are related by a global phase shift; the winding
              must be invariant under it. no designated solution exists.
schedule ctl  vary the reset-to-capture delay. a clock-bound statistic moves.
provenance    the couplings are the public graph; no answer is loaded or written.
```

## 8. Pre-registration, fixed before the run

```text
hypothesis    S_ring(0.6) > 0.02, S_rand2reg(0.6) > 0.02, difference > 0.05 with
              disjoint 95 per cent CIs
effect size   from E36: 0.1910 versus 0.0882
seeds         20 resets per cell; the simulated sd of a rate is ~0.01, so the
              difference 0.10 is > 5 sigma even at half the simulated precision
falsifier     S within 0.02 of zero for both graphs, or the two graphs within 0.02
decision      INSTANCE -> the carrier is physical, L5 candidate
              CLOCK    -> S moves with the reset schedule; class 2, label and stop
              NO SIGNAL-> estimators disagree, or phase coherence below 0.5
```

## 9. Restoration law

The substrate is restored when `J = 0` and all phases are reset to the reference. The
verification is a KS test of the recovered phases against uniform, plus a digest of the
coupling array before and after the cell. No answer is written: the instance has two
ground states and no designated solution.

## 10. Bench survey

```text
EVO4      card 1, bound, S32_LE 4 ch 48 kHz. as a DAC it is clean. its own input
          reads a 1 kHz tone at 12.5x and the winding is rejected (E40).
HDA       card 2, ALC887-VD, line in. 923-1347x on the same tone, winding accepted
          (E40). this is the working ADC on the bench.
MCU       none: no /dev/ttyUSB*, no /dev/ttyACM*, no /dev/serial/by-id
FPGA      none
board     none
```

The minimum hardware is absent. The only physical input is a mains sensor; the EVO4 is
an audio codec, not a coupled-oscillator network. Neither can be programmed with a
coupling matrix.

## 11. The ask

To run the cell, the bench needs the eight-oscillator board and the microcontroller in
section 5. Either of these satisfies it:

```text
A  build the minimum board from the BOM (parts only, the EVO4 is already here)
B  supply any analog coupled-oscillator / oscillator Ising machine with programmable
   couplings and a phase readout, in the 1-20 kHz band or with its own ADC
```

A digital spin sampler is not a substitute, for the reason in section 4. The readout
end is already validated on real devices (E40: rates match to 0.0074 turns/s, ordering
survives, estimators agree 4/4). The missing element is the board and its MCU. Until
they exist, the cell is specified and not run, and the gap to `d` remains closed only in
principle, by class 5.
