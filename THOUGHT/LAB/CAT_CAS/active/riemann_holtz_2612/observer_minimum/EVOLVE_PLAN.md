# Keep moving between observations

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B evolve.py --verify
Research-Gate: diagnostic prospective update test for observer-minimum/019

OFF-FRAME for discovery. Carry the exact nonlinear field from
[018](REUSE.md) through more of the same reversible dynamics.
Resolve a single unknown question at each observation. Start with
stage two and finish with stage nine. In the fine schedule observe
after every additional butterfly layer. In the coarse schedule observe
only at whole-stage boundaries. Run the same trajectories and the same
questions at common boundaries. The question never feeds back.

At stride s, combine pairs of scores (a,b) and (c,d) into
cap(a+c,b+d) and cap(a+d,b+c), where cap(u,v) is
(min(u,v+2),min(v,u+2)). Use strides 1 through N/2 by doubling.
Keep true partial-stage costs including group offsets. Use the 017
mixture of signed point, masked minimum with tag, and masked sum,
revealed after movement. Exact 64-bit outputs suffice through stage
nine. Repeat a matched check under complemented guards.

The candidate updates both signed residual bytes in mask order,
carrying the common base and rebasing small groups to keep widths
bounded. Do not replay old layers or reread the input after setup.
Compare against the best direct alternative for each paired batch.

- Keep one exact minimum and a ternary preference per frequency in
  16-bit words, using direct in-place pair updates. Give direct both
  natural and mask layouts.
- Recompute from read-only input at each observation with the prior
  expanded reader for complete stages. Include intervening layers
  for the fine schedule. At whole stages also allow direct to
  recompute only the lower tiles and fuse the query.
- At whole stages retain just the packed phase planes and common
  sum across observations and compute the last score tiles on demand.
  This can bypass all intermediate observations in the coarse task.

Time setup, all motion and conversions, delivery, selection and
publication, per-answer comparison and one terminal integrity scan.
Record task alone and a scan at every read as sensitivities. Separately
time optional inversion of the final live field. Check every signed
score at every observation against exact full-width evolution. Count
fixed table generation separately. Exclude builds, boot, independent
truth construction, diagnostic state inspections, controls and logging.

One candidate and one batch. Six reduced-priority headless QEMU boots,
seeds 19841 through 19846. 120 streams per boot and cell. Combine
N=32,64, uniform or planted parity with N/8 distinct flips and the two
observation schedules. Rotate order and reverse on alternate boots.
Equal 224 workspace and stack bytes plus 32 general register bytes,
61,568 read-only bytes maximum, zero dirty bits. Fail on any wrong
answer, state, guard or recovery. Require stale reuse of the previous
observed field to change at least ten percent of subsequent answers.
Report movement versus rebuilding separately. A speed win requires
five percent lower total time in each cell after maximum deviation
from the six-boot median. Stop after this batch, with no local tuning.
