# Can retaining all reachable changes repay the codec?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B rank_guest.py --verify
Research-Gate: diagnostic prospective protocol for trial 007

Use the [conditional code](BOUNDARY_MINIMUM.md) on 1,024 slots and 2,048
hands. Each walk starts at zero and has exactly 220 online unit steps.
A batch shares one input and setup, with free public resets of position.
The algorithm must output the initial count and each answer per walk.
No precomputed ranks or calibration. Test one random walk, one sweep,
16 random walks and 16 walks with concentrated boundary mass and local
reversals. Include the last to expose repeated four-bit overflows. Use
two panels per cell, alternating direction for sweeps, independent and
half-antipodal ordinary histograms. Six fresh boots 9311 through 9316.
Use the pooled and aligned ports of trial 006 at 4096 ticks per 16-bit
word, also zero pacing as a control. Vary method order across boots and
panels. Include all workspace clearing, setup, encoding, decoding, input
and output, movement, resets, spills and port waits in elapsed guest time.

## Two separately matched comparisons

- Strict 624 bytes. Give each 256 data bytes, 224 guarded stack bytes,
  112 port bytes and 32 register bytes. Use the three conditional subsets
  of the proof with a nine-bit negative count and streaming binary arithmetic
  code, interleaving subset decisions in increasing distance order.
  This changes the serialization to avoid large integer temporaries. Check
  the worst-case precision bound. Compare to the trial 006 nibble conversion
  and a horizon-aware variant spending spare space on wider central entries.
- Reference rank. Use the exact Python colex ordinal with its block offset.
  Give every arm 256 data bytes, 3,328 temporary bytes, a 512-byte stack,
  the same 112-byte port and 32-byte register allowance. Charge all space
  and clearing. Erase construction temporaries before decoding. Allow eager
  decode once into that workspace. Include the ordinary nibble method and
  a full-width on-demand table permitted to exploit the same extra room.
  This measures the literal format at equal larger budgets only.

Test all methods at both port policies under their respective allocation.
A direct comparison includes the ordinary packed arm in each group and the
fastest matched control per boot. Both codes must avoid every source access
after construction. A single 220-step walk needs at most 952 logical reads
for ordinary packed even with overflow (512 plus two per move). An eager
codec reading every reachable pair starts with little opportunity there.
Many walks over the same source can instead force repeated fallback.
Measure the cost even in the unfavorable single-walk case at Raúl's request.

## Decision

Require at least 5% lower total time than the faster matched control after
subtracting maximum absolute deviation from each median of six paired boot
ratios in every primary stratum. Report individual regimes and controls.
Check exact output against independent circular sums, source and command
integrity, untouched dirty guard, stack and workspace guards, half-turn
complement replays, host agreement on traffic, original ordinal and
streaming code. Validate zero unpaced waits. No additional dirty bits.
All guest code and constants together must fit 61,568 page-rounded bytes.
Fixture generation, oracle comparisons, verification hashes and serial
reporting are outside timing. No score for a failed check, no follow-up
tuning. Preserve failures. Run only the existing reduced-priority headless
Lab launcher. No hardware inference.
