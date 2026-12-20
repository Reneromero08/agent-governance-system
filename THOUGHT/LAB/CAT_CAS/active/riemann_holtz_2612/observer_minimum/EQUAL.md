# Same clean memory, scarce input bandwidth

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B equal.py --verify && python3 -B equal_audit.py
Research-Gate: diagnostic closed trial 006 with no interval win

[Frozen comparison](EQUAL_PLAN.md) · [Guest](equal.c) · [Stack switch](equal_stack.S) · [All measurements](EQUAL_TABLES.md) · [Boot records](equal_boots.json) · [Decision](../../../../_research/gates/observer-minimum/006.result.json)

**The moving answer cache lost all 96 bandwidth-limited comparisons at
equal workspace.** The packed direct update won 92 and the tagged direct
update won four. The previous large lazy table was excluded. A direct
algorithm can keep a compact change at each boundary and reconstruct
the next count from the current one. This is itself a use of the
clock's geometry. The experiment distinguishes two representations,
and cannot rule out geometric approaches generally.

## Same task and same cap

On a 2m-slot circle, read an immutable histogram of 4m hands and output
the count in a moving half-circle, initially and after each of 16m unit
steps. All methods receive the same on-line movements and source. The
[prior experiment](BANDWIDTH.md) let a 3,072-byte direct table compete
against a 512-byte answer cache on the larger ring. Here each method gets
the same partitioned workspace, including the input port.

| Slots | Data allowance B | Stack | Port | General registers | Total allowance |
|---:|---:|---:|---:|---:|---:|
| 256 | 64 B | 224 B | 112 B | 32 B | 432 B |
| 256 | 128 B | 224 B | 112 B | 32 B | 496 B |
| 1,024 | 256 B | 224 B | 112 B | 32 B | 624 B |
| 1,024 | 512 B | 224 B | 112 B | 32 B | 880 B |

The stack allocation includes call control and spills. A separate assembly
entry stores the prior stack pointer inside the reservation. The largest
compiler bound was 16 bytes of entry metadata plus 88 for packed updates,
40 for port access and 32 for replenishment, totaling 176. Guard bytes
surround stack, port and array. The inactive array suffix is also checked.
The port allowance includes two 32-byte lines, tags, counters and timing
state. All eight 32-bit general registers are charged even though one
is the stack pointer. Unused stack is not reassigned to data.

This is a kernel workspace limit. Common harness code prepares and checks
fixtures on a separate stack. The timer/dispatch frame is 48 bytes and
the guest orchestration frame is 896 bytes outside the kernel allocation.
The combined executable uses 20,480 page-rounded read-only bytes under the
61,568-byte cap and 77,024 writable bytes including the harness, test data
and stack reservations. Inputs, instruction stream and write-only output
are excluded from clean workspace. No kernel uses output as scratch.
The benchmark checks memory boundaries by compiler analysis and canaries,
not page isolation. No dirty bits were borrowed. The separate 4 KiB dirty
guard, input and commands matched after every job.

## What to keep at a boundary

For a forward crossing of position i, the count changes by
h[i+m]−h[i] with indices modulo 2m. Crossing the opposite boundary or
reversing direction negates the change. So m signed changes suffice.

- **Packed direct.** During the required first-half sum, keep each
  first-half bin in four or eight bits. On the first encounter of that
  boundary, fetch the opposite bin and replace the stored bin with the
  signed change. The visited span tells which meaning applies. A unit
  walk has crossed every intervening edge. Once the span reaches m,
  every residue has been visited. An all-ones code signals an overflow.
  Reread the missing bin or both endpoints as necessary. Four-bit entries
  directly hold initial counts 0…14 or changes −7…7. Eight-bit entries
  hold 0…254 or −127…127. No clipping or assumed bound on bin populations.
- **Other direct controls.** Rolling reads two bins per step. Central
  prepares a fixed strip of answers with rolling fallback. Tagged stores
  full-width first-half bins near the origin, replacing them with changes
  on demand. Outside that strip it reads both endpoints.
- **Moving intervals.** The original keeps B/2 exact 16-bit answers.
  The second version keeps B offsets from the initial count using one
  byte each. Out-of-range offsets trigger exact boundary reads. Both
  update a contiguous interval of recent positions and evict on movement.
  A new answer normally needs two source words. Packed updates often
  need one on the first crossing and zero on later visits.

## Outcome under the tight cap

Each entry divides the quicker of both interval methods by the fastest
of four direct methods within a boot, then takes the median over six
boots. The ± term is maximum absolute deviation from that median.
Lower than 1 favors the interval. The gate required ratio plus margin
at most 0.95 for **every** cell. This optimistic selection is a diagnostic
comparison, not a deployable method that knows the future.

| Slots | Data B | Random, pooled | Random, aligned | Sweep, pooled | Sweep, aligned |
|---:|---:|---:|---:|---:|---:|
| 256 | 64 | 1.262 ± .028 | 1.521 ± .146 | 15.114 ± .204 | 15.100 ± .371 |
| 256 | 128 | 1.275 ± .039 | 1.546 ± .179 | 15.414 ± .084 | 15.389 ± .021 |
| 1,024 | 256 | 1.053 ± .062 | 1.150 ± .036 | 15.187 ± .195 | 15.105 ± 1.117 |
| 1,024 | 512 | 1.095 ± .032 | 1.188 ± .061 | 15.448 ± .526 | 15.429 ± .347 |

The closest case was 1,024 slots, 256 data bytes and pooled random
motion. The 5.31% median deficit is smaller than the 6.21-point margin.
That individual gap is uncertain. No boot in that cell favored either
interval. Ordered sweeps expose the cost of eviction on every step.

### 1,024 slots and 512 data bytes, random motion

| Method | Mean source reads | Median pooled ticks | Median aligned ticks |
|---|---:|---:|---:|
| Rolling | 16,896 | 69,310,016 | 36,263,550 |
| Central | 1,663 | 7,189,417 | 5,211,166 |
| Tagged | 1,543 | 6,721,691 | 4,620,109 |
| Packed | 657 | 3,140,315 | 3,227,730 |
| Byte offsets | 801 | 3,465,892 | 3,810,103 |
| Original interval | 801 | 3,428,459 | 3,773,970 |

The original interval still eliminated about 95% of rolling source reads.
Packed eliminated about 96%. The top direct choice varies between boots,
so a ratio of these column medians can differ from the matched comparison.
With pacing disabled the intervals won 43 of 48 random comparisons.
Direct methods won the other five and all 48 unpaced sweeps. This
control keeps the port code and disables waiting only.

## Verification and limits

Six reduced-priority headless QEMU boots, seeds 8861–8866, took 33.45 s
including verification. Each used eight panels per cell, with independent
and half-antipodal populations. Rows share identical panels across budgets.
The streams are paired, not 96 independent draws. A guest preflight
concentrated all hands on each possible slot for 32-, 64- and 128-slot
circles, testing both directions with reversals, both budgets and both
ports. These cases exercise overflow fallback.

Pooled mode grants 16 arbitrary 16-bit reads. Aligned mode transfers a
32-byte line and retains the two most recent lines. A grant takes at
least 16 × 4096 guest TSC ticks after job start or the previous grant.
Time includes clearing the workspace, port setup, stack switching,
ingestion, online control, overflow handling, waits and every output
store. No external calibration is needed on this exact grid. The
quickest interval spent at least 84.75% of its aggregate time waiting
across the primary cells. Unpaced waits were zero. These are emulated
source constraints, not measurements of a physical memory bus.

All 47,195,136 timed answers and 23,597,568 half-turn control answers
passed exact guest checks. Fixture generation, audits, control replays
and serial reporting are outside timing. Host replay checks source hashes,
stream signatures, every access count and grant total against independently
generated address sequences. A second replay uses prefix sums and verifies
the scores, bounds and tables. Run the two REPRO commands here. The raw
serial format follows the prior bandwidth study with B inserted after m
and methods ordered as in the results table. [Scores](equal_pairs.json)
and [per-method costs](equal_costs.json) cover all strata. All 16 primary
timing requirements failed. Stop interval tuning.
