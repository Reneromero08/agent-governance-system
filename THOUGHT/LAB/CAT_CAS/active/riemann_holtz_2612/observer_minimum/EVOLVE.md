# The field moves between questions

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B evolve.py --verify && python3 -B evolve_audit.py
Research-Gate: diagnostic paired observation schedules and stopped signed-byte test 019

[Stationary field](REUSE.md) · [Frozen protocol](EVOLVE_PLAN.md) · [Guest](evolve.c) · [Timing ledger](EVOLVE_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/019.result.json)

**We can update the field without starting over.** In every paired
QEMU comparison the fastest direct method carried state forward.
The useful representation depended on when the observer could ask a
question. Maintaining two immediately readable scores at every site,
the approach that worked well for a stationary field, cost more than
the best direct update in all 48 comparisons.

| When a question arrives | Winning state across observations | Best update / best rebuild | Updated signed bytes / best direct |
|---|---|---:|---:|
| After each layer | One minimum and a three-way preference per frequency | 0.222 | 1.257 |
| After each stage | Two phase planes and a shared sum | 0.555 | 2.480 |

Each entry is the median of 24 paired total-time ratios. A stage has
five layers at 32 sites or six at 64 sites. These columns answer
different questions. The first measures the value of keeping state
instead of recomputing from the source. The second compares the
registered candidate with direct algorithms that can keep state too.

## The actual movement

Start at stage two of the [nested decoder](DEFER.md). Continue through
stage nine, with no new input or answer feedback. In a layer pair sites
separated by the current stride, doubling the stride each layer. For
incoming pairs (a,b) and (c,d) the outputs are

    cap(a+c, b+d)      and      cap(a+d, b+c)
    cap(u,v) = (min(u,v+2), min(v,u+2))

For example, on eight sites with only bit zero set, stage two starts
with pairs (26,24) and (26,28). One layer turns them into (52,52)
and (52,50). The best message among those four entries moves from
1 to 3. Both new pairs follow from the old ones alone.

After each scheduled move, the observer asks for one signed score,
the cheapest eligible message with its score, or a sum over an
eligibility mask. The guest reveals only the current question. The
same inputs see the same questions at every shared stage boundary.
The fine schedule also asks about intermediate states, for 36 or 43
observations per trajectory. The coarse schedule asks eight times.
Both schedules compute exact costs. No reset at a stage boundary.

Using the previous observed field to answer the current question
changed all 131,040 post-initial answers. Absolute costs grow, so
a more informative check ignores the cost entirely. Among masked
minima, the selected message changed in 30,251 of 36,781 layer
transitions (82.2%) and 6,371 of 6,591 stage transitions (96.7%).

## How to update the geometry

- **Live signed bytes.** Keep two residual bytes per frequency in
  the mask order used in trial 018, plus a 64-bit base and eight
  16-bit offsets. A cost is the base plus twice the sum of the
  octet offset and its byte. Update the two affected pairs in place.
  At the third layer subtract the floors of the two four-site
  groups and carry their sum in the octet offset. Later layers add
  offsets of paired groups. At the last layer absorb the one shared
  offset into the base. The base doubles each layer. This preserves
  even the partial-stage absolute costs without rereading the input.
- **Direct words.** A pair always differs by zero or two. A 16-bit
  word can hold its smaller residual in half units and a digit for
  which polarity wins or whether they tie. A local nine-case rule
  updates both digits and the excess costs. Rebase at the end of
  each stage. Natural frequency order won seven layer comparisons,
  and mask order won 17. Both use the same exact rule.
- **Direct phase state.** If the observer waits for a whole stage,
  every incoming minimum contributes equally to each complete score.
  Only their sum and the signed preferences need to cross the
  boundary. Advance those 24 bytes and prepare the lower octet
  results for the current readout. The retained state is one stage
  behind the readout, allowing the next update to start from it.
  This method won all 24 stage comparisons. It needs fresh readout
  tiles but never replays the trajectory from the source. The global
  sum alone cannot price a partially mixed group.
- **Rebuilding controls.** Replay reconstructs the latest complete
  stage from read-only input, then advances the intervening layers
  when needed. At complete stages it uses the original expanded
  reader. The coarse schedule also admits a faster rebuild that
  only prepares lower tiles and fuses the requested selection. All
  direct methods have the same input, tables and memory allowance.

The live byte method still reads quickly. In the 64-site uniform
layer workload its median readout cost was 77,868 guest ticks per
trajectory versus 82,468 for mask-ordered direct words. Motion cost
113,202 versus 68,106 ticks. The readout saving could not cover the
updates. This is why the fixed-field winner changed.

## Precision and recovery

At stage nine a score is at most 64^9 = 2^54. The packed message
and cost fit under 2^63, and even the sum of 128 scores is at most
2^61. For byte updates all residuals use half units. Relative to the
sum of the individual minima, a four-site block can cost at most
three extra units. One polarity mismatches at most two preferences
and one inversion suffices to select the other. After subtracting
both four-site floors, the combined residual is at most six. At
most three more layers double that to 48. The next stage's first
two layers can reach at most 192 before rebasing. The initial
stage-two residual is at most 33 by the same polarity argument on
64 sites. Group offsets fit in 16 bits. For direct words the start
of a stage after rebasing is at most 33 half units, so even the
unrebased bound 64 × 33 fits alongside the two digit bits.

The [joint inverse](RETURN.md) recovers the source from the final
trits. Summing the final minima also lets the inverse recover the
initial zero base. The guest performed this recovery on the live
method after every trajectory without source access and timed it
separately. The state being recovered was clean workspace. Zero
borrowed bits required restoration.

## Full costs and checks

| Sites | Schedule | Input | Live / direct ± spread | Live / rebuild | Best update / rebuild |
|---:|---|---|---:|---:|---:|
| 32 | Layer | Uniform | 1.290 ± 0.144 | 0.327 | 0.256 |
| 32 | Layer | Planted | 1.308 ± 0.015 | 0.313 | 0.238 |
| 32 | Stage | Uniform | 2.145 ± 0.244 | 1.360 | 0.641 |
| 32 | Stage | Planted | 2.436 ± 0.015 | 1.451 | 0.595 |
| 64 | Layer | Uniform | 1.242 ± 0.020 | 0.259 | 0.208 |
| 64 | Layer | Planted | 1.239 ± 0.029 | 0.257 | 0.207 |
| 64 | Stage | Uniform | 2.637 ± 0.127 | 1.429 | 0.546 |
| 64 | Stage | Planted | 2.661 ± 0.075 | 1.449 | 0.541 |

Each row uses six boot ratios. Spread is the maximum absolute
deviation from the median. Baselines are selected by total time
on the same batch. The live candidate lost all 48 comparisons with
or without verification. Charging a full scan after every observation
still left the best update ahead of rebuilding in all 48.

- [Plan](../../../../_research/gates/observer-minimum/019.plan.json)
  frozen at 3821118ad. Six reduced-priority headless QEMU 10.2.1 boots,
  GCC 15.2.0, seeds 19841–19846. Launch to exit summed to 17.408329
  host seconds. Each cell has 120 inputs per boot, uniform or planted
  parity with N/8 distinct flips. Rotate order, reverse on alternate
  boots. The first compilation used four excess stack bytes for a
  direct conversion. Converting backward in place fixed it before
  the first boot. No measured run was discarded.
- 2,880 paired inputs across both schedules. All 136,800 scheduled
  questions passed for each common method, plus inverted-guard
  reruns. The two stage-specific alternatives each passed 23,040
  observations and controls. Every signed cost was inspected at
  every observation. The [independent audit](evolve_audit.py) solves
  aligned blocks directly from the start of each stage using
  enumerated local inversions and checks the serial signatures.
- 256 clean bytes per method including 32 register bytes. Stack,
  workspace and switch bounds within 224 are 212 live, 216 natural,
  204 rotated, 212 replay, 160 lower-tile rebuild and 188 phase.
  Read-only image 53,248 bytes under 61,568. Score and transition
  tables take 34,010 bytes. Regenerating and checking the shared
  tables took 0.23 host seconds separately. The writable segment
  uses 64,368 bytes including the verifier's full trajectory, timing
  arrays and harness stack. Input and answer ports are eight bytes
  each and the current question port is 24 bytes.
- Total includes clearing, dispatch, switches, input, indexing,
  all updates and conversions, question delivery, observation,
  publication, return, each output comparison and one terminal
  scan of the input, output, stack guards and 4,096 tape bytes.
  The [ledger](EVOLVE_TABLES.md) includes task alone, all scans and
  optional inverse. Intermediate scans and score inspections can
  affect execution conditions. Builds, boot, fixtures, independent
  truth, diagnostic inspections, control reruns and logging are
  outside the primary totals.
- [Replay](evolve.py) checks the [raw logs](evolve_boots.json),
  [metrics](evolve_costs.json) and [gate evidence](evolve_pairs.json).
  The registered signed-byte method missed its margin. Stop local
  tuning. These results cover ongoing autonomous evolution with
  known observation schedules. Input edits, feedback from the
  observer and surprise observation times remain untested.
