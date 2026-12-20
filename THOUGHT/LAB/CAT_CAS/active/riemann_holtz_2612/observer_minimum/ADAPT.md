# What survives when packed changes can move too?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B adapt_guest.py --verify && python3 -B adapt_audit.py
Research-Gate: diagnostic closed comparison of online placement strategies in trial 009

[Protocol](ADAPT_PLAN.md) · [Guest](adapt_guest.c) · [Measurements](ADAPT_TABLES.md) · [Decision](../../../../_research/gates/observer-minimum/009.result.json)

**Adaptation eliminated the previous 48-edge advantage.** On fresh panels
of that workload, both adaptive packed algorithms matched the minimum
source traffic of the stacks. Adaptive stacks took 2.8–2.9% longer than
the faster adaptive packed method, depending on the port. Only two of
21 paced comparisons passed the 5% threshold. Both needed a port that
puts opposite endpoints in conflict. Keep packed updates as the default
and stop local tuning.

## Direct check on the earlier winning case

These are new measurements under pooled bandwidth. All arms start from
the same histogram within a panel. Each job includes initialization and
220 movements. Time is the median of six boot means in guest ticks.
[Trial 008](STACK.md) had no control that could shift its wider fields.

| Method | Mean reads | Mean grants | Total ticks |
|---|---:|---:|---:|
| Four bits plus last change | 867.45 | 54.68 | 3,591,263 |
| Wider central fields plus last | 867.45 | 54.68 | 3,592,006 |
| Moving wider fields | 614.55 | 38.85 | 2,566,431 |
| Reuse unreachable fields | 614.55 | 38.85 | 2,561,647 |
| Original stacks | 614.55 | 38.85 | 2,598,179 |
| Adaptive stacks | 614.55 | 38.85 | 2,637,445 |

The moving packed window can hold 72 exceptions in a span of 72 edges.
It followed the 48-edge band. The stack interval averaged 15 hits and
145.45 evictions. Its five entries could retain immediate neighbors but
could not hold a whole traversal. Once traffic matched, packed indexing
cost less.

## Did adapting the stacks help?

On the pooled single-edge reversal, the first expensive change stayed in
the interval for 219 hits. That cut total time by 61.9% against original
stacks, from 5.73 million to 2.18 million ticks. A packed last-change
register already achieved about 2.18 million. On four adjacent large
changes the interval averaged 160.88 hits without an eviction. Pooled
time fell by 22.4% against original stacks and effectively tied the best
packed method. An ordinary random walk had no interval hits in these
panels. Checking the interval still cost time.

The table divides adaptive stack time by the fastest of the four packed
methods in each boot. Each entry is the paired median plus or minus the
maximum absolute deviation. Values below one favor adaptive stacks.

| Workload | Pooled | Two-line LRU | Side-reserved |
|---|---:|---:|---:|
| Random | 1.032 ± .028 | 1.038 ± .016 | 1.033 ± .040 |
| Sweep | 1.002 ± .002 | 1.003 ± .005 | 1.003 ± .004 |
| One large reversal | 1.004 ± .011 | .996 ± .003 | .994 ± .006 |
| Central concentration | 1.006 ± .006 | 1.008 ± .004 | 1.008 ± .004 |
| Displaced 48-edge band | 1.029 ± .003 | 1.028 ± .002 | 1.029 ± .003 |
| Two successive bands | 1.011 ± .006 | .973 ± .002 | .726 ± .001 |
| Four large changes | .999 ± .007 | .972 ± .006 | .908 ± .004 |

Adaptive stacks beat the faster of the two adaptive packed methods in
41 of 126 paced pairs and the best of all four packed methods in 39.
With pacing disabled those counts were 4 and 0. Panels repeat across
ports and rates. These pairs are not independent observations. The
[tables](ADAPT_TABLES.md) give both comparisons and the stack ablation
for every cell. [Scores](adapt_costs.json) retain all boot ratios.

### The two margins that passed

The side-reserved policy selects one of two lines using bit 8 of the
word address. Opposite endpoints are separated by 512 words, so each
can evict the other. All methods see the same policy.

- **Two successive bands.** Adaptive stacks used 27.4% less time than
  the fastest packed method under this policy. The original stacks
  were already 0.5% quicker than the adaptive stacks. The latter took
  39 grants against 54.4 for reclaimed packing. Pooled grants were 39
  for both. The pooled timing advantage disappeared.
- **Four large changes.** Adaptive stacks used 9.2% less time than the
  best packed control and 22.2% less than the original stacks. The
  reclaimed method had to reread two large initial bins per job on
  average. Its 39.97 side grants compared with 36.18 for the stacks.
  Under LRU the advantage over packing was 2.8%. Under pooled bandwidth
  it was under 0.1% and inside the measured spread.

Letting either side pick its fastest measured policy in hindsight leaves
no workload with a 5% median saving. The largest saving then is 0.24%.
This is a sensitivity check. It does not assume an online policy selector.

## How placement works

All methods learn from the input and encountered crossings. None sees the
workload identity or future steps. The input is 1,024 read-only bins with
a fixed population of 2,048. Before the first step every method ingests
the first 512 bins.

- **Adaptive stacks.** A change with magnitude above seven activates a
  five-entry interval between the [two stacks](CURSOR_COST.md). Each entry
  occupies two bytes. A hit changes the cursor without popping or pushing
  a Rice code. At a miss, bring the adjacent change into the interval.
  When full, return the far change to the opposite stack. The interval
  follows the walk after activation. This policy uses the observed size
  as a cost signal and never uses measured future latency. The original
  stacks isolate the effect of this intervention.
- **Moving fields.** Store 440 low nibbles in spatial order. Use the
  other 36 bytes for 72 high nibbles. Shift the window just far enough
  to admit a representable overflow. Retire outgoing extended entries
  with an explicit miss marker. Charge the shifts during both ingestion
  and movement. Values beyond the extended range use exact rereads.
- **Reclaimed fields.** Use the moving region for initial bins. Keep
  each newly encountered change in its original low nibble plus one
  byte taken from two unreachable positions. Number edges −220…219.
  At the first forward crossing of edge d≥0, even the earliest arrival
  leaves minimum reachable position 2d−218. The two fields at −220+2d
  and −219+2d are now dead. Use their byte d. For a leftward crossing
  of edge −1−d, use byte 219−d by reflection. Prefixes to the right
  and left cannot exhaust more than 220 distinct edges in total, so
  their reclaimed byte ranges never collide. Earlier writes could not
  have overwritten a still reachable edge. This uses the finite horizon
  and fails with unrestricted resets. A 12-bit escape covers extreme
  values by exact reread. All packed arms keep the last change.

## Fixtures, accounting and checks

The first five families use fresh seeds and the previous distributions,
except that the reversal places 1,920 hands at one endpoint and scatters
128 independently. All 2,048 at one bin is a preflight case. The shifting
case puts 48 hands on each edge of two 16-edge regions beginning at
distances 0 and 88, alternating endpoints. It revisits the first region,
travels to the second and reverses there. The last family puts 480 hands
on each of four adjacent edges starting 40–71 steps away. Remaining hands
are uniform. The protocol's two reversal sentences interrupt the description
of the two successive bands. These are distinct workloads.

All methods get 256 data bytes, 224 guarded stack bytes, 112 port bytes
and 32 general-register bytes, totaling **624 clean bytes**. Neither
candidate nor controls borrow any dirty bits. Stack metadata is charged
to registers and call frames. The adaptive stacks use 229 bytes for
codes, 16 for signs and 10 for the interval. The last data byte is checked.
The largest compiler call-chain bound including stack entry is 164 bytes.
The guest uses 28,672 page-rounded read-only bytes and 28,960 writable
bytes including harness, reserved stack, commands, fixtures and output.
The dirty guard is a separate 4 KiB.

Full time runs from workspace clearing through the output stores and
stack return. It includes port setup, grant waits, detection, shifts,
evictions, fallbacks and all movement. No calibration or offline tables.
Fixture creation, oracle checks, fingerprints, serial reporting and launch
are outside timing. Pacing charges 4,096 ticks per word in grants of 16.
Zero pacing retains port bookkeeping. The rates model a bottleneck in QEMU.

Six reduced-priority headless boots 10091–10096 took 9.55 seconds including
checks. Each cell aggregates ten panels per boot. All 3,341,520 timed and
1,670,760 half-turn control answers agreed with exact prefix sums.
Sources, commands, guards and dirty tape stayed intact. Each stack method
met the 512-plus-span bound on all 3,780 jobs including controls.
[Host replay](adapt_guest.py) checks both final stack fingerprints against
separate Python models, traffic and timings from [raw serial](adapt_boots.json).
The fingerprints are 32-bit checks. [Audit](adapt_audit.py) shares fixtures,
independently reconstructs interval events, availability, source transfers,
outputs and timing summaries, and checks both reclamation directions.
No general computational or catalytic advantage was established.
