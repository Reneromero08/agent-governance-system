# Reopen with immutable input and price each reread

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B readonly.py --verify
Research-Gate: diagnostic preregistration only without measured outcomes

Raúl authorized rereads of the original input. A source that stays available
requires no reconstruction. Keep the previous no-reread and existence tests
closed. The new question is how much of the future count function to keep
when a miss can consult the source.

## Frozen comparison

On 2m slots, N=4m hands, report the initial half-circle count and every
subsequent count after online unit moves. Use m=32 or 512 and T=m/2 or
16m. For each size and horizon run unbiased random walks and one-direction
sweeps (direction alternates between panels). Use both the original list
of hand positions and a separately supplied indexed histogram on identical
worlds. Both formats are immutable 16-bit arrays. The histogram row is
conditional on its availability. The list arms that index the data pay
for construction inside timing. Never give the list solver a free index.

Candidate: keep the most recently covered contiguous interval of up to
K=m/2 counts, indexed circularly. Each new position is at most one past
an endpoint. If outside, read the two boundary bins for a histogram or
rescan the list to get the new count. Clip the opposite endpoint on eviction.
No clearing or tag table needed. A returning walk can skip source accesses
and a short horizon needs no complete table. This could save nearly all
post-initial reads on local walks. A sweep without a return is the adverse
case. Also measure K=8 as a fixed diagnostic, never select between widths.

Controls for both formats: direct rescanning at each position, incremental
counts (build a histogram when input is a list), in-place prepared counts
for all starts, and a half-table using opposite complements. Give the
list case a separate one-pass signed difference array control. Give the
histogram case a direct version caching just the last directed edge for
immediate reversals. Use the fastest matched direct aggregate within each
boot and stratum. Include K=8 in this envelope. Report all widths, initial
and subsequent logical 16-bit source reads, derived storage, frame sizes
and the speed/space tradeoff. Cost separation to test: on an indexed
source a hit replaces two loads and arithmetic with one stored count.
On the list it avoids rescanning, while a full index can still dominate.
Do not confuse the resulting memory savings with a time claim.

Six fresh boots 5141–5146, 12 fresh panels per stratum per boot. Alternate
uniform and half-antipodal hands. Rotate arm order across panels and reverse
across boots. Time one full stream including first calls, setup, ingestion,
rereads, all online updates and output stores. No calibration on this
discrete grid. Charge control, stack, arrays and static footprint. Exclude
common fixture generation, result checking, timing reports, input/guard
audits and boot from kernel ticks. Use the existing headless QEMU profile.
Check every output, both inputs and all 4096 guard bytes after every job.
Replay stream digests and logical miss counts independently from seeds.
Erase all miss corrections (hold the first count) and require errors.
Complement the guard and require exact answers. No borrowed bits.

Freeze one mechanism, two named capacities. Use ratios of aggregate guest
ticks to the direct envelope. Require K=m/2 to save 5% after subtracting
the maximum absolute deviation from the median of six ratios in every
one of 16 strata. Stop at this comparison, including on a failed control.
Publish the whole decision even if the mechanism only helps storage.
