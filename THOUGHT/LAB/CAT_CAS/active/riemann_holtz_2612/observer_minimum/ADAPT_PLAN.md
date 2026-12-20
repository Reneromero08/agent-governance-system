# When both boundary representations can adapt

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B adapt_guest.py --verify
Research-Gate: diagnostic protocol for trial 009

Raúl asks whether moving capacity to costly crossings pays when packed
changes can do it too. [Trial 008](STACK.md) put its hardest band outside
the 72 wider central fields. Let the controls move those fields. Keep
the original task of one online 220-step walk on an immutable 1,024-bin
histogram of 2,048 hands with an initial answer and one per movement.
Only fresh commands and previously charged reads may inform adaptation.

## Frozen implementations

- Candidate: two Rice stacks with an interval of five exact signed
  changes between them. Activate on an observed change too large for
  ordinary nibble storage. Move the interval with the cursor, retain
  contiguous neighbors, and push displaced values back into the stacks.
  Crossings inside the interval need no Rice movement. Charge promotion,
  lookup and eviction. The original stacks serve as an ablation.
- Packed controls: last-change nibble packing, central mixed width with
  last change and two adaptive methods, also with a last-change register.
  One shifts 72 high nibbles to cover observed overflows of input bins
  or signed changes, marking evicted values for exact fallback. The other
  uses that adaptive space for large initial bins, then extends observed
  changes with bytes reclaimed from unreachable edges as the walk advances.
  Exact fallback on any unrepresentable value. Both may learn during
  the initial scan. No hint about the position or size of the next band.

## Matched test

Use six fresh reduced-priority headless QEMU boots 10091 to 10096.
Ten paired panels per workload and boot. Retain the five previous
workload families with new inputs and paths where randomized. These
are ordinary random and sweep, a single near-maximal reversal, central
concentration, and the displaced 48-edge stress band. Add two bands
Concentrate 1,920 hands at the reversal and scatter 128 independently.
Use the exact 2,048-hand extreme in preflight only.
visited in sequence with a change of location, and several adjacent
very large changes with repeated reversals. The latter two test whether
moving the interval repays replacement. Include directions, alternate
endpoint sides and complement each source for a negative control.
Rotate method order, reverse on alternating seeds. Reuse the pooled,
two-line LRU and side-reserved models under 4096 ticks per word and
with pacing disabled. Keep the side-port conflict diagnostic separate.

Allow 256 data bytes, 224 guarded stack bytes including entry, a
112-byte two-line port and 32 general-register bytes for every method.
Zero borrowed bits, 61,568 page-rounded read-only bytes. Include workspace
clearing, port waits, setup and calibration if used, detection, shifting,
spill, conversion, readout and every output store. Exclude fixture setup,
verification, harness and serial reporting. Check stack bounds, every
output, complemented tape guard, intact inputs, exact word counts and
grants. Reconstruct the adaptive decisions in a separate host model.
Require both stacks to attain 512 plus path span reads on every job.

Measure total time against the faster adaptive packed control and also
the fastest of all four packed methods per boot. Report original stacks
separately. Require 5% savings over the four-arm envelope after maximum
absolute deviation from the median of six boot ratios in every paced
cell. Check interval activation and actual hits on repeated expensive
crossings. Causal control is the original two stacks on identical data.
No pacing means no deliberate wait. Signal is the fraction of candidate
jobs reaching the probe bound. Noise is complementary control errors.
One candidate comparison. Stop on failure without local tuning.
