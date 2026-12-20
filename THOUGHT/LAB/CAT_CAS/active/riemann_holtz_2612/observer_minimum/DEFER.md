# Keep the field until the last question

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer.py --verify && python3 -B defer_audit.py
Research-Gate: diagnostic exact composition and stopped timing trial 016

[Previous experiment](RETURN.md) · [Frozen protocol](DEFER_PLAN.md) · [Guest](defer.c) · [Timing ledger](DEFER_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/016.result.json)

**The fastest method waited.** It carried every phase preference
through all intermediate computations. Once it knew which question
was last, it calculated only the winning message and exact cost.
Keeping the final field available for another computation costs extra.
No method needed a borrowed bit.

## Two states the first answer cannot separate

Set just bit zero or just bit one of a 16-site input. Each entry below
gives (message, exact cost). Both have a first sum of minima of 98
and the same winning cost pair (1,3). Look instead at the first
nonwinning frequency. Its cost pair is (9,7) in the first input
and (7,9) in the second. The next operation uses that difference.

| Input in hex | Stage 1 | Stage 2 | Stage 8 |
|---|---|---|---|
| 0001 | (0, 1) | (1, 100) | (17, 1789569704) |
| 0002 | (0, 1) | (3, 100) | (16, 1789569704) |

We can bound what any algorithm could recover from an early answer
alone, with no input reread or other state. For each early answer,
group all inputs giving it. The best possible guess on a uniform
distribution is the most frequent later answer in the group.
Sum those frequencies over groups. This is exact even with unlimited
processing after the cut. Exhausting all 65,536 inputs gives 174 first
answers. Of these, 142 have multiple future messages at both horizons
when counted separately.

| Available after stage 1 | Stage 2 exact hits | Stage 8 exact hits | Stage 8 message hits |
|---|---:|---:|---:|
| Message and cost | 8,364 | 10,660 | 15,934 |
| Also sum of minima and winning trit | 8,414 | 10,808 | 15,998 |
| Live field and sum | 65,536 | 65,536 | 65,536 |

One first answer permits 96 distinct stage-eight answers. Even with
the extra two quantities the largest group still has 96 alternatives.
At least seven more binary bits are needed in the worst case for that
group. This says nothing about the cost of producing those bits.

An additional offline check replaces the field by just one intermediate
message and score at different cuts. The optimal exact hits at stage
eight using stages 1 through 7 respectively are 10,660, 22,208, 9,456,
18,752, 9,210, 18,608 and 8,996. Even a decision one step early can
erase much of what the last operation needs. Closer in time does not
guarantee more useful information in a projected answer.

## What crosses each boundary

For site j start with costs (x[j], 1−x[j]). At each stage score
every parity pattern k, swapping the costs where k and j have odd
overlap. Combine adjacent pairs on a binary tree. If the two raw sums
are a and b, the option of inverting the block for two units gives
(min(a,b+2), min(b,a+2)). The N resulting pairs indexed by k become
the next N leaves. Only at the end choose the least cost, breaking
ties by the smallest message 2k+polarity. This is a nested pattern
problem. The last message answers a different question from the first.

A leaf contributes its smaller cost regardless of polarity. Thus **all**
future candidates receive the sum S of the incoming minima. Each
gap is zero or two after the first layer. Store every signed gap as
a trit in two bit planes and S as an unsigned 64-bit integer. For the
initial binary layer the gap is one. This is sufficient for exact
continuation. It does not explicitly retain a list of past minima.

For trits u,v the two frequency branches carry sign(u+v) and
sign(u−v). This transformation is its own inverse on all nine pairs.
When both are nonzero exactly one branch pays an extra gap. Otherwise
neither pays. At stride s the contribution of each such pair to the
sum across frequencies is gap × N/(2s). Accumulate these contributions
as D. A whole stage sends S to N×S+D. Reverse the strides, recompute
D from the recovered operands, subtract it and divide exactly by N.
No previously saved answer or input copy enters reversal. On these
inputs each score is bounded by N^r after r stages. The largest sum
is at most 2^54. A score and eight message bits fit in 64 bits.

At 16 sites, 28,672 trajectories repeat a phase vector within eight
stages. Across the QEMU fixtures 49 of 6,144 do so within their
respective horizons, all at 32 sites. A repeated trit vector alone
does not repeat the accumulated score. No run used a cycle shortcut.

## Observation, erasure and timing

A passive observer calculated every intermediate winner separately
and kept the field. Final answers agreed in all 6,144 primary cases.
Dropping all nonwinning trits at the first handoff while retaining
the exact S and the winning trit changed all 6,144 complete answers.
The message itself changed 5,930 times (96.52%). The erasure test
is one intervention. The small-space bound above also covers optimal
recovery from the stated summaries.

The passive observer performs additional projections, including work
also used in propagation. Its cost measures these extra reads in this
implementation. It sets no lower bound for a fused observer. The
median passive / matched deferred time over 48 pairs was 1.973.
Reading early without feedback caused no change to the dynamics.

| Sites | Stages | Inputs | Messages changed / 768 | Passive / deferred | Field / best direct ± spread | Return / best direct | With all checks |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 2 | Uniform | 721 | 1.779 | 2.027 ± 0.498 | 2.762 | 1.200 |
| 32 | 2 | Planted | 756 | 2.012 | 2.039 ± 0.193 | 2.738 | 1.202 |
| 32 | 8 | Uniform | 716 | 2.184 | 1.285 ± 0.040 | 2.162 | 1.138 |
| 32 | 8 | Planted | 721 | 2.185 | 1.309 ± 0.037 | 2.222 | 1.144 |
| 64 | 2 | Uniform | 752 | 1.741 | 2.278 ± 0.279 | 3.139 | 1.330 |
| 64 | 2 | Planted | 765 | 1.695 | 2.253 ± 0.116 | 3.169 | 1.332 |
| 64 | 8 | Uniform | 753 | 1.989 | 1.350 ± 0.037 | 2.285 | 1.198 |
| 64 | 8 | Planted | 746 | 1.976 | 1.358 ± 0.035 | 2.280 | 1.192 |

Ratios are medians over six paired boots. Spread is the largest
absolute departure from the registered best-candidate median, which
equals the forward median in every cell. Return includes the full
forward computation and inverse. The last column compares fastest
eligible totals including verification on both sides.

Explicit cost pairs took 1.41–3.18 times the full forward field time
across cell medians. The strongest direct methods also use packed
phases for the first R−1 stages. They fuse the last stage with
selection using four- or eight-site tables. They avoid writing every
terminal trit and computing the next sum. Fixed direct won 37 pairs,
looped direct 11. Looped direct by itself beat the full field on
all 48 pairs. Direct won all 48 even counting integrity checks.
The gap narrows at depth eight because the methods share most of the
work. This comparison establishes the price of keeping a reusable last
state for a task that requests one final answer. It cannot establish
a general advantage for geometry over an algorithm allowed to use it.

## Cost and replay

- [Plan](../../../../_research/gates/observer-minimum/016.plan.json)
  frozen in bfbcea36b. Six reduced-priority headless QEMU 10.2.1
  boots with GCC 15.2.0, seeds 16511–16516. Each boot ran 128 jobs
  in each of eight cells, rotating and reversing order. Planted
  words have N/8 distinct flips. Launch through exit totaled
  3.850710 host seconds. Guest counter ticks here describe QEMU.
- Equal clean limit 256 bytes including 32 general register bytes.
  Assembly switch, workspace and compiler stack bounds in bytes
  are 192 explicit, 152 looped, 156 fixed, 164 passive, 168 field
  and 172 return within 224. Packed state takes 24 of those bytes.
  Input and output are separate eight-byte ports. Zero dirty bits.
  The harness checks all 4,096 guarded tape bytes, stack guards,
  input and output. Writable guest segment including verifier,
  reference arrays and harness stack totals 19,888 bytes.
- The shared read-only image occupies 49,152 page-rounded bytes
  under 61,568. [Fixed tables](defer_constants.py) take 36,026 bytes.
  Generating and checking them once took 0.29 host seconds in a
  separate replay. No case-specific tables, training or calibration.
- Timed work includes clearing the workspace, dispatch, switching
  stacks, input, encoding, propagation, exact accumulation, lookups,
  terminal selection, optional inverse, publication and return.
  [All times](DEFER_TABLES.md) also show common checks and state
  inspections separately. Fixture creation, independent truth,
  diagnostic interventions, complemented runs, logging, compilation
  and boot are outside the per-job timings.
- All six arms passed 6,144 jobs and 6,144 complementary controls
  apiece. The full inverse restored each input and initial base.
  Guest diagnostics compared the live trits, base and decision with
  full-width independent trees at every stage. The [host replay](defer.py)
  propagates arbitrary-precision pairs and validates the [raw logs](defer_boots.json),
  [costs](defer_costs.json) and [gate evidence](defer_pairs.json).
  The [second audit](defer_audit.py) enumerates local sets of block
  inversions, reconstructs fixture signatures, checks the timing
  ledger and exhausts the 16-site input space.

**Stop local tuning.** Keep the future distinctions until their
last use. A speed claim needs an advantage over a direct method
that can defer its own observation. This trial found none.
