# The arithmetic locus

**Question:** does any experiment perform the modular arithmetic in the carrier, or is
the arithmetic always software/CPU and then encoded?

**Answer:** no experiment performs the modular arithmetic in the carrier. The
arithmetic is software or sender-side CPU code; the carriers transmit labels or
readouts.

## Inventory

```text
experiment   arithmetic location              carrier role
E156         Python pow, a^j mod N           none; QPE is simulated
E116 / E90   Python QPE simulation            none; post-processing at n=2048
E23          Python reversible tape           none; tape is a workspace
E159         C modpow on the sender core      square-wave phase label
E151         none                             sender-owned phase transmitter
E166-E174    none                             supplied phase readout
E165         cache/address modulo             physical recurrence, not modular
```

E159 is the closest hardware case. It computes `modpow` on the sender core and then
sets the drive phase to `val/nm`:

```c
static uint64_t modpow(uint64_t a,uint64_t x,uint64_t mod){...}
...
val=(int)modpow((uint64_t)a,(uint64_t)x,(uint64_t)nm);
phase=(double)val/(double)nm;
```

The receiver tracks the label. The E159 report states the result:

> The E151 channel is a phase transmitter, not an arithmetic phase source. It follows
> the phase the sender sets, whether that phase is a small-order arithmetic value, a
> large-order arithmetic value, or a random null. The arithmetic origin of the phase is
> not visible at the receiver.

## The carrier status

The substrate is the catalytic tape. The external inventory is recorded in
`goals/HARDWARE_SURVEY.json`: an EVO4, an HDA codec, and no programmable logic or
quantum device. That is a statement about optional carriers, not about the programme.

```text
tape              the catalytic tape is present and is the substrate
tape-native line  E156 carries the orbit on the tape and restores it
external probe    optional corroboration, never the critical path
phase source      the 2049-qubit device is one carrier, not the only route
```

## What would count as a tape-native arithmetic experiment

```text
1  the orbit as a reversible program on a dirty tape: borrow, disturb, extract the
   period, uncompute, SHA-256 verify. E156 is the working instance.
2  the random-base phase source on the same tape, with the small-order control and
   the random-phase null.
3  an external modular multiplier, if it is built, is corroboration of the carrier;
   it is not the programme and it is not required for a result.
```

The tape-native random-base source is the open problem. The external build is not the
next step.

**Tape-native status:** the tape-native orbit loop is E156; the random-base extension is
the next experiment.
**Representation proof:** the orbit is a public reversible program; the tape carries it
without a device.

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit as a reversible program on a dirty tape
tape-native loop: borrow -> disturb -> extract the period -> uncompute -> SHA verify
repro: python3 experiments/E156_compressed_orbit_qpe.py
hardware dependency: none
```
