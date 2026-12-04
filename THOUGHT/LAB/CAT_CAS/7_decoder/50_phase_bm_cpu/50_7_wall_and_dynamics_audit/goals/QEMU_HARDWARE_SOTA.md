# QEMU hardware SOTA (2026-12-03)

Sources checked with the browse plugin (DuckDuckGo, vendor pages). This is a design
note, not a claim that the lab has any of this silicon.

## 1. Extropic TSU: thermodynamic sampling unit

The closest hardware class to the lab's entropic tape. A TSU is a probabilistic
computer: a network of pbits, each a programmable analog Bernoulli circuit, sampled by
Gibbs sampling over an energy-based model

```text
E(x) = -( sum_i b_i x_i + sum_{i<j} x_i w_ij x_j )
```

with local communication and thermal fluctuations. The TSU 101 explainer is from
2025-10-29; the 2026 coverage includes the Z1T transformer claim and a $75M CHIPS
letter of intent.

```text
https://extropic.ai/writing/tsu-101-an-entirely-new-type-of-computing-hardware
https://extropic.ai/writing/thermodynamic-computing-from-zero-to-one
```

Mapping to `qemu_phase_tape`:

```text
pbit / phase cell   the phase/pi cell; the analog state
bias b_i            the public score s_i
coupling w_ij       the public J matrix
Gibbs / noise       the deterministic entropic source
readout             a sample or a mean, not a stored argmax
```

## 2. Coherent Ising machines

DOPO-based CIMs encode each spin in one of two stable phase states and couple the
oscillators optically; 2026 brought a versatile large-scale microwave-to-optical
platform and a perspective toward a million spins.

```text
https://www.nature.com/articles/s41377-026-02225-5
https://www.nature.com/articles/s42254-026-01010-y
https://arxiv.org/abs/2611.39193
```

Mapping: the phase/pi cell is the DOPO phase; J is the Ising coupling; the readout is
the phase pattern or winding. This is the closest physical picture of the phase tape.

## 3. Reversible adiabatic computing

Vaire's Ice River test chip (22 nm CMOS, 2025) demonstrated net energy recovery:
1.77 for a capacitor array and 1.41 for an adder; the second chip was announced in
2026.

```text
https://vaire.co
https://www.eetimes.com/vaire-demos-energy-recovery-with-reversible-computing-test-chip/
https://reversibility.org/programming/news/vaire-second-chip-2026
```

Mapping: the lab's SHA-256 restoration is logical reversibility; Vaire is physical
energy recovery. The QEMU device models the logical half, not the energy claim.

## 4. CXL Type-3 computational memory

QEMU models CXL 2.0+ Type-3 memory; 2026 silicon includes the XCENA MX1 computational
memory device. This is the memory-mapped tape path: a large tape in a CXL Type-3
device, with near-memory compute.

```text
https://www.qemu.org/docs/master/system/devices/cxl.html
https://www.servethehome.com/xcena-mx1-cxl-computational-memory-device-at-hot-chips-2026
```

Mapping: the current `qemu_phase_tape` BAR is 32 KiB; a CXL Type-3 tape can be much
larger and is the natural next memory carrier.

## What E183 says

The E183 device added a coupling matrix and a deterministic entropic source. The first
run used the full score bias. The public ring and the random-coupling null both hit the
target; the null-score case did not. The bias dominates, so the coupling is not the
carrier yet. This is not a hardware failure; it is the EBM design lesson: the TSU puts
the problem in `b + J`, and a strong bias hides J.

The next device must make the coupling bind:

```text
1  weaken or zero the bias b
2  put the public problem in J (the coupling is the only carrier)
3  read a sample or a mean from the entropic source, not a stored argmax
4  compare to the full scan and the random-coupling null
5  keep the SHA-256 tape restoration
```

The CXL Type-3 path comes after the coupling binds. No physical board is the next step.
No jackpot.
