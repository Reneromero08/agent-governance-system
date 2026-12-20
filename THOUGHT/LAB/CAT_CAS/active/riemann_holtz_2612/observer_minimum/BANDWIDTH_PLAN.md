# Does a source bandwidth limit change the read-only result?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bandwidth.py --verify
Research-Gate: diagnostic preregistration without measured outcomes

Raúl requested a bandwidth-bound test of the earlier moving interval. Keep
its K=m/2 rule unchanged. Replace the ordinary memory interface with a
shared rate contract for every arm. No raw-list transformation. The 95%
observation was on indexed histograms only. Report every rate and walk.

Each job starts with an empty guest-side credit bucket. An initial grant
of 16 reads takes 16r guest TSC ticks. Subsequent grants may arrive no
sooner than 16r ticks after the previous grant. Unused time cannot bank
additional grants. Any 16 requested bin addresses may share a grant.
Computation can overlap replenishment. Charge the final partial grant.
Time enforced waits inside the guest. No per-access sleep or post-hoc
penalty. r=0 keeps accounting but disables pacing. Test 0, 256, 1024
and 4096 ticks per 16-bit bin, the last the primary condition. This
models source payload throughput. Address latency, physical cache lines,
movement instructions and local workspace are outside the rate cap.
Every command and output store is inside elapsed timing.

Freeze six fresh boots 6721–6726. For m=128 and 512 use 2m bins,
4m hands, 16m moves, eight panels per boot alternating independent
and half-antipodal hands. Use fresh unbiased random walks and monotone
sweeps alternating direction. Reuse each panel at all rates. Rotate arm
and rate order, reverse arm order on alternate boots. Include first calls,
setup, all input, output and control. Exclude fixture generation, oracle
checking, boot and guard setup. No calibration of the integer grid, no
borrowed bits. Preserve all source and command words. Report storage,
source requests, granted bandwidth, observed stall and fenced TSC time.
Check every answer with an independent circular prefix oracle. Verify
the opposite starting configuration by swapping histogram halves and
complementing the unused guard on an unpaced control replay.

Direct controls include rolling two-bin reads, the original prepared
table, a one-pass prepared table retaining the initial half, a fixed
central strip of K prepared answers with rolling fallback at equal array
budget, and a lazy direct table retaining the first half and filling both
opposite answers on first visit. All can draw from the same bursts.
The prior random walk needed about 792 interval reads versus 16,896
rolling, 1,534 prepared or 1,023 with one-pass preparation. A lazy table
can use even fewer than the interval. Include it in the fastest control
per boot. A sweep is the adverse test.

One candidate, one run. Require 5% lower full elapsed cost than the
fastest control after maximum absolute deviation from the median of
six paired ratios in every primary stratum. Require over half the
candidate time in enforced waits at the primary cap, zero wait unpaced,
all words intact and all outputs exact. Report sensitivity and the
uncapped control without selecting rates. Stop on failure. No claim
about host memory, physical devices or non-histogram sources.
