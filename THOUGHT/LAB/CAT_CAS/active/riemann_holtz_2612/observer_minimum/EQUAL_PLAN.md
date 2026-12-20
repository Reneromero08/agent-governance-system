# Equal workspace under limited source bandwidth

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B equal.py --verify
Research-Gate: diagnostic preregistration without measured outcomes

Raúl asks whether the interval beats a genuinely space-limited direct
solver. The previous lazy table used 6m array bytes versus m. Give each
solver the same partitioned clean RAM allowance. At each m=128,512 test
B=m/2 and B=m bytes for data. Add a dedicated 224-byte call stack including
control, spills, return addresses and stack switch metadata, a 112-byte
port allocation including its two lines, and the same eight 32-bit general
registers (count 32 bytes). Total allowance B+368. Check compiler stack
bounds and runtime guards, clear all reusable workspace before each method,
and charge initialization. No additional clean tables, no borrowing,
no rereading outputs or future commands. The harness, executable and
immutable source are separately reported. The dirty guard stays untouched.

Retain the histogram task, grant logic and online interface of the
[previous study](BANDWIDTH.md). New six boots 8861–8866, 2m slots, 4m hands,
16m steps, eight panels per cell alternating independent and half-antipodal
hands. Random walks and monotone sweeps alternating direction in pairs.
Within a panel all methods get identical inputs. Rotate method and rate
order and reverse method order on alternating boots. Test pooled credits and
two aligned 16-bin lines. Require 4096 ticks/word as the primary bandwidth
limit. Replay zero pacing as a control. Check all outputs by circular prefix
sums, independent host replay of counts and transfers, half-turn complements,
source, command and tape guards. Preflight concentrated inputs, both
directions, both budgets, both ports and every method before timing.

The new mechanism is bounded in-place conversion of initial source values
into direct boundary updates. Use four or eight bits per edge. Track which
edges have been visited by the span of the unit walk. Unrepresentable
values force exact reads. Also test a tagged central on-demand table that
overwrites initial bins with answers, a prepared central strip, and rolling.
Compare each to the original interval of B/2 exact counts and an interval
of B byte-sized offsets from the initial count with exact overflow fallback.
The interval can avoid repeated input on overflow-heavy boundaries but
the direct strategy can reuse the initial scan on first visits. Sweeps
are the adverse locality control. No arbitrary input restrictions.

Score the best interval time against the best direct time per boot (an
optimistic envelope, also show both fixed methods). Include clearing,
initial scan, port setup, command processing, updates, rereads, output,
and workspace switching. Exclude fixture generation, audits and serial
reporting. Require a 5% saving after maximum absolute deviation from
the six paired median ratios on all 16 primary strata, at least half
of winning interval time stalled in every primary aggregate, no waits
at zero pace and zero correctness or guard errors. Two fixed interval
variants, one experiment. Stop after this comparison. No tuning.
