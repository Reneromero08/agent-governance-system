# When do two boundary stacks pay for themselves?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B stack_guest.py --verify && python3 -B stack_audit.py
Research-Gate: diagnostic mixed outcome of closed trial 008

[Probe theorem](CURSOR_COST.md) · [Frozen protocol](STACK_PLAN.md) · [Guest](stack_guest.c) · [Full tables](STACK_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/008.result.json)

**Keep packed changes as the default.** Two stacks reduced total QEMU time
on a deliberately difficult walk that repeatedly crossed 48 large changes
away from the origin. With pooled reads they used 24.6% less time than the
fastest tested direct method. With a two-line LRU cache they used 30.1%
less. Every boot showed a saving on this case. Only those two conditions
and the same walk on a third port met the registered 5% margin. Twelve
other conditions failed. Stop local tuning.

## Full elapsed cost

Each entry divides stack time by the best of four direct totals in the
same boot. Entries below one favor stacks. The table shows six-boot medians
and the maximum absolute deviation from each median. All three policies
charge 4,096 guest ticks per 16-bit word in 16-word grants.

| Single 220-step walk | Pooled | Two-line LRU | One line per side |
|---|---:|---:|---:|
| Random | 1.009 ± .002 | 1.011 ± .001 | 1.010 ± .002 |
| Sweep | 1.001 ± .002 | 1.001 ± .001 | 1.001 ± .002 |
| Single large change, repeated reversal | 2.741 ± .097 | 2.707 ± .066 | 2.728 ± .042 |
| Large changes near start | 1.017 ± .005 | 1.020 ± .007 | 1.021 ± .009 |
| Large changes in displaced band | .754 ± .018 | .699 ± .015 | .143 ± .009 |

Across the 90 paced comparisons the stacks beat ordinary nibble packing
53 times. They beat all four direct controls 20 times, 18 in the displaced
band and two near-ties on pooled sweeps. **Without pacing they lost all
90 comparisons even to ordinary packing.** The 90 pairs reuse panels and
are not independent draws. [Paired ratios](stack_costs.json) and
[all per-method times](STACK_TABLES.md) include the unpaced controls.

### Why the displaced band matters

Ten panels per boot shared one source and command sequence across all
methods and policies within each panel. The band begins 40–71 steps from
zero in either direction. Place 32 hands on one endpoint of each of 48
consecutive boundaries, alternating sides. Scatter the remaining 512 hands
uniformly. Approach the band and repeatedly traverse its length. This
forces values beyond four bits outside the wider central region and more
exceptions than the tagged cache can hold.

| Pooled band | Mean words | Mean grants | Median setup ticks | Median online ticks | Median total ticks |
|---|---:|---:|---:|---:|---:|
| Ordinary packed | 871.12 | 54.90 | 2,103,037 | 1,499,714 | 3,605,563 |
| Packed plus last change | 865.12 | 54.55 | 2,100,840 | 1,481,461 | 3,584,926 |
| Mixed width plus last | 865.12 | 54.55 | 2,101,071 | 1,482,316 | 3,583,720 |
| Tagged exceptions plus last | 835.18 | 52.67 | 2,100,366 | 1,357,711 | 3,458,014 |
| Two stacks | 616.88 | 39.02 | 2,100,736 | 505,313 | 2,606,250 |

Phase medians need not sum to total medians. Setup includes clearing,
stack entry, port initialization and ingesting the first half. Online
cost includes all remaining reads, waits, moves, local coding, output
stores and return. The price of reloading overflowing pairs exceeded
the cost of moving short stack entries. With pacing off the stack took
1.61 times the fastest pooled control on this same band.

**The largest ratio depends on the port.** The side policy uses bit 8
of the word address to choose a cache line. Endpoints separated by 512
words collide. An overflow can alternate two misses on every reread.
The tagged method needed 279.52 fills versus 39.02 for stacks. This
amplifies the gap far beyond LRU. As a descriptive sensitivity check,
allowing each side its fastest measured policy within each boot gives
a median ratio of .754, ranging from .736 to .768. This selection uses
hindsight. The study did not test adaptive placement of the wider fields.
A known 48-edge region could fit inside 72 wider fields. No universal
separation or natural frequency of this stress case follows.

### Controls that removed the advantage

- Ordinary walks used independent uniform placements or half the hands in
  opposite pairs. On pooled random walks stacks and mixed width both read
  534.43 words on average. All methods read 732 on sweeps.
- Put 64 hands on each of 16 alternating central endpoints and scatter
  the rest. Pooled stacks took 31.4% less time than plain packing, but
  mixed width already matched their 534.22 reads. Stacks took 1.7% longer
  than the fastest control.
- Put all 2,048 hands at one crossing and reverse every step. Stacks
  used exactly 513 words. Remembering the last exact change used 513.6
  on average and the same 33 pooled grants. The stacks repeatedly moved
  a 515-bit entry and took 2.74 times the best direct time.

## Implementation, resource checks and reproduction

All arms start with the same immutable 1,024 bins, 220 online commands
and separate output. Each receives 256 data bytes, a 224-byte guarded
call stack, 112 bytes including the input buffers, timing and grant
counters, and 32 bytes for general registers. Total **624 clean bytes**.
No borrowed bits. The [guest](stack_guest.c) charges the full time
from workspace clearing through the final store and stack return.
The common timer and setup timestamp are inside the measurement.
Fixture generation, checking, reporting and boot time are outside it.
There is no calibration or offline table. Input and output are excluded
from kernel workspace. The guest checks the source and commands after
each run and never uses output as scratch.

The ordinary control packs one nibble per opposite pair. The second adds
a last-change register. The third spends the 256 bytes on 72 central
bytes and 368 nibbles. The fourth uses 440 nibbles and twelve direct-mapped
three-byte exceptions. Both also remember the last change. All four read
exact values on a miss. Stacks share 229 bytes of magnitude codes and use
16 bytes of signs, with scalar metadata in charged registers and stack.
The unused 11 bytes are checked. Short entries use a masked read and
write, long ones use a bit loop. Nothing is ranked globally.

The largest compiler call-chain bound is 156 bytes including the stack
switch. Runtime canaries guard the arrays, port and stack. The guest has
20,480 page-rounded read-only bytes and 28,960 writable bytes including
test harness, reserved stack, fixtures and output. The 4 KiB dirty guard
is separately checked. The same reduced-priority headless launcher as
trial 007 ran six boots, seeds 9721–9726, totaling 6.96 seconds including
verification. Every method also ran preflight extremes and the sign reuse
witness in both directions.

All 1,989,000 timed answers and 994,500 half-turn complements agreed with
the circular count oracle. All 2,700 stack jobs including controls read
exactly 512 plus the walk span. Both applicable grant minima held.
[Host replay](stack_guest.py) checks source hashes, guard results, timing,
traffic and 32-bit fingerprints of final stack bytes against the Python
model on original and complemented panels. [Second replay](stack_audit.py)
shares fixtures and reconstructs prefix sums, cache traces, totals, ratios
and tables from [raw serial](stack_boots.json). The rates model a source
bottleneck inside QEMU. This experiment establishes no catalytic speedup.
