# Derive the geometry from the question

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
Research-Gate: diagnostic standing research objective and first preregistration

**Persistent Lab objective · Raúl · Codex-KB151-Audit.** Given an observation P
and allowed future operations, find the smallest state that can answer every
legal future question. Build it, try to break it, then determine whether the
whole computation benefits. Work personally. Preserve negative results here.

For a deterministic system, identify x and y exactly when P(w x) = P(w y)
for every legal word w, including the empty word. For a common alphabet
this relation survives each operation a because w a is itself a word.
So transitions on classes are well defined. Any exact online machine that
cannot reread its input must distinguish every pair of different classes
or it fails on their separating suffix. The quotient realizes that bound.
This minimizes discrete states. Encoding, update time, continuous dimension
and reversible implementation require their own arguments. If operations
are permutations on a finite space they induce permutations of the classes.
Irreversible initialization still needs an explicit cost.

[Two hands with one label](../../c_wall_2_multitape/catalytic_2026/TORUS_READOUT.md)
show why present agreement is insufficient. [The last sensor study](../observer_qemu/README.md)
stays closed. Here we change the state retained across operations, without
changing the instrument. Do not resume the stopped B5 evaluator either.

## First trial · anonymous clocks

Receive N hands on 2m equally spaced positions. At each online ±1 movement
of a shared window report the exact count in its first m slots, including
the initial answer. No identities or separate hand movements. Two opposite
hands contribute one forever. Predict that retaining only opposite-bin
differences reduces memory traffic enough to save at least 5% overall.

Freeze m=32,512 with N=4m and horizons m/2 and 16m. Six QEMU boots with
new seeds 3701–3706, alternating arm order. At each size use 48 fresh
panels per boot, alternating independent uniform hands and panels with
half the hands in opposite pairs. Random ±1 words. Time each complete job
including clearing, ingesting all hands, exact arithmetic, initial count,
updates, control and every output store. Include the first invocation.
Input generation, exhaustive output comparison and tape audits are shared
harness work outside timing. Record executable, clean arrays and stack,
precision, setup and launch costs. No calibration, additional dirty bits,
preloaded answers or unpriced precomputation. A smaller table can eliminate
half the bin clearing and one of two boundary accesses. That potential saving
must survive ingestion and compete with a prepared lookup on long words.

Compare one signed difference per pair against the best aggregate time in
each boot and stratum among a sliding histogram, precomputing all window
counts and raw rescanning. Give all equal access to the same input and
window sequence. Check every answer against independent direct counts.
Erase differences while keeping the initial answer to test necessity.
Reverse hand order and complement unused tape to test invariance. Verify
all small states and a failure under independent movement. Record six
paired ratios per row, median and maximum absolute deviation. Require
5% savings after that margin in every row. One candidate, one round.
Stop on failure. Only a changed mechanism with a new prediction and
fresh cases can open another trial. Persist decisions and replay links
in this directory and on the Lab board.

## Decision ledger

[Completed assessment and recovery proof](CONCLUSION.md) · [Executable construction](recovery.py)

The objective remains a standing Lab reference. This investigation is
closed with a mixed result. A new mechanism needs a concrete separation
against direct sufficient statistics and fresh cases before measurement.

- [Anonymous clocks](README.md) · exact state count, all 24 timed comparisons
  lost. The registered trial is closed.
- [Nonlinear reversible phases](SHEAR.md) · one-bit readout, exact minimum
  and constructive witnesses. Direct moment updates can implement the same
  transitions. Close by equivalence before spending a timing budget.
- [Existence under arbitrary jumps](OCCUPANCY.md) · solved the exact
  state count and measured canonicalization against three direct controls.
  Four of nine regimes cleared the threshold. Five failed, so this trial
  is closed. Density alone cannot justify retuning it.

## Reopened by Raúl · read-only source

[Registered successor](READONLY_PLAN.md). Keep the original data available,
restore only borrowed bits, and compare computation, reads and clean state
against direct QEMU algorithms. The earlier reconstruction lower bound is
conditional on removal of the source and a requirement to recover it.

[Verified read-only result and workspace tradeoff](READONLY.md) · [All methods](READONLY_TABLES.md)

Reopened objective completed. The readable source removes the recovery
field. Two indexed probes per move suffice with a current count. The
moving interval cut rereads on local walks but missed all timing margins.
Close trial 003 and retain its direct baselines for future experiments.

## Bandwidth follow-up requested by Raúl

[QEMU bandwidth decision](BANDWIDTH.md) · [All measured costs](BANDWIDTH_TABLES.md)

Trial 004 failed a backward-step check. Trial 005 used fresh panels and
added aligned transfers. With the input bottleneck verified, on-demand
direct indexing won all primary random walks and one-pass preparation
won all sweeps. Stop interval tuning. Carry both direct controls forward.

## Equal clean memory follow-up requested by Raúl

[Matched workspace QEMU result](EQUAL.md) · [Full tables](EQUAL_TABLES.md)

Under the same partitioned workspace and scarce source bandwidth, packed
or tagged boundary changes won every matched comparison. The direct
algorithm itself exploits opposite boundaries. Close trial 006 and keep
the packed baseline for any future comparison.

## Boundary information after trial 006

[Exact conditional and finite-horizon minimum](BOUNDARY_MINIMUM.md).
The direct winners used the opposite-pair geometry. Given the current
count, a 256-byte field can predict all counts for the next 220 unit
moves on 1,024 slots without further input. The worst case at 221 moves
needs 2,050 bits. This is an information bound. Trial 006 stays closed.

## Trial 007 · cost of a guaranteed horizon

[Paid encoding and decoding in QEMU](RANK.md) · [Timing tables](RANK_TABLES.md)

Both the 624-byte streaming implementation and the literal rank with
separately charged scratch lost every paced pair to ordinary packed changes
at their respective matched caps. Zero online reads did not pay for
acquisition and access. Keep the information guarantee. Stop local tuning.

## Cost of the observer's transitions

[Source-access theorem and cursor construction](CURSOR_COST.md).
For any single walk through 220 steps, 512 plus its span is the exact
worst-case source word count. Two adjacent stacks and time-limited
sign reuse achieve it with 256 bytes of retained state. The bound
does not price local work. No new guest timing or reopening of trial 007.

## Trial 008 · local movement with two stacks

[QEMU result](STACK.md) · [Full comparisons](STACK_TABLES.md)

Two stacks attained the word bound on every job. Only the deliberately
displaced overflow band met the timing margin under all three paced
policies. Without pacing the stacks lost all comparisons. Retain packed
controls and stop local tuning. The observed benefit depended on bandwidth
and recurring exceptions outside the controls' coverage.

## Trial 009 · both sides adapt

[Costed comparison](ADAPT.md) · [Results and placement checks](ADAPT_TABLES.md)

Moving the wider packed fields erased the prior displaced-band result.
Two of 21 timing margins passed under the side-reserved port only. On
one of those the original stacks were already quicker. Reusing expired
fields provides an exact finite-horizon packed control. Stop local tuning.

## Safe forgetting beyond the clock

[Future answers and dirty restoration](FORGET.md) gives a cut-by-cut
test and a nonlinear tree example. Track which histories can still be
distinguished by either a legal future output or the required return of
the tape. Update the tape transformation before discarding its last
witness. The direct and aligned observers have the same information
minimum in this example. A catalytic benefit would require lower total
transition cost against a direct observer with identical reuse rights.

## Trial 010 · computing through the return step

[Shared AND-tree operations in QEMU](FUSE.md) · [All timing controls](FUSE_TABLES.md)

The restored byte can supply a necessary masked operand. A charged
snapshot also allows XADD to compute a result and return the original
register value simultaneously, followed by a tape store. Both mechanisms
passed the exhaustive byte checks. The best shared arm lost all 48
matched comparisons to direct computation. Stop local tuning.

## Trial 011 · reverse playback

[Restoration as reconstruction](REVERSE.md) · [Paired costs](REVERSE_TABLES.md)

Interior return steps recover earlier samples. Only the last step is
pure cleanup. All 24 QEMU pairs favored restoration over checkpoint
replay and direct register reversal over restoration. Stop local tuning.
Before another test, eliminate the dirty offset algebraically and check
whether the resulting clean recurrence already fits.

## Trial 012 · disjoint alternatives

[An exact one-bit handoff gap](PAIR.md) · [Full timings](PAIR_TABLES.md)

Input-dependent legal questions change the memory bound. With disjoint
candidate pairs, a selected member identifies both the pair and the
borrowed selector. Direct needs one more clean bit or a late source
probe in the worst case. Free choice of when to read gave direct all
18 QEMU timing pairs. Preserve the space result and stop local tuning.

## Trial 013 · observation after autonomous motion

[Wave decoder](WAVE.md) · [Interactive cube](wave_cube.html) · [Timings](WAVE_TABLES.md)

Fixed rotations and wiring produced the exact correlation peak. Replacing
the state by intermediate signs changed 18,145 of 18,432 decisions. The
same endpoint admits a direct transform. Direct won all 36 QEMU timing
pairs. Preserve the distinction between carrying amplitudes and reading
signs. Stop local tuning. No borrowed memory was needed.

## Trial 014 · nonlinear propagation

[Block errors and phase costs](BEND.md) · [All timings](BEND_TABLES.md)

The nonlinear cap broke axis-order independence. A base cost and a
three-valued phase difference let direct bypass the upper trajectory.
Direct won all 36 QEMU pairs. Four senders per unperturbed burst word
made recovery ambiguous by construction. Stop local tuning. Check
sender identifiability before any future claim about recovering input.

## Trial 015 · joint reversibility

[Phase inversion and cost return](RETURN.md) · [All timings](RETURN_TABLES.md)

Correction to 014. Individual height clipping merges values but the
paired ternary fields already distinguish every received binary word.
A triangular update also makes the cost state reversible. The shortcut
still works with exact input return. Direct won all 36 timing pairs.
Keep the full state separate from the terminal observation. Stop tuning.

## Trial 016 · compose before observing

[Deferred readout and exact recovery bounds](DEFER.md) · [All timings](DEFER_TABLES.md)

The fastest direct chain retained every phase preference until the
last operation. Intermediate readouts alone changed no answers.
Erasing nonwinning preferences changed 5,930 of 6,144 messages.
Even an optimal predictor with only the first answer can recover
just 10,660 of 65,536 exact eighth answers at 16 sites. Materializing
the last field lost all 48 paired QEMU comparisons. Stop local tuning.
Count what future operations still require at each decision boundary.

## Trial 017 · question revealed after preparation

[Unknown terminal question](LATE.md) · [Full costs](LATE_TABLES.md)

Point queries separate all 2^N inputs. Without rereads, any exact
representation needs N bits. The read-only input can itself supply
those bits. A packed terminal field answered faster after reveal in
34 of 48 mixed comparisons and lost all 48 on total cost. The best
prepared direct alternative also retained every necessary distinction.
Stop local tuning. Keep response latency separate from total cost.

## Trial 018 · many observations on one unchanged field

[Break-even report](REUSE.md) · [Interactive curve](reuse.html) · [Ledger](REUSE_TABLES.md)

The strongest direct method kept both signed residuals per frequency
in mask order. Its pooled median beat partial caches from four questions
and cleared the spread rule from 28 through 64. The earlier packed
field briefly led at three questions and had no lasting break-even
against the strongest direct alternative. Stop local tuning. Retaining
information and choosing how the observer accesses it are distinct costs.

## Trial 019 · motion between questions

[Live updates](EVOLVE.md) · [Full costs](EVOLVE_TABLES.md)

The field continued from stage two through nine. The strongest direct
method carried state forward without replaying the input. With layer
queries it kept a minimum and a ternary preference per frequency.
With whole-stage queries it carried phase planes and a shared sum.
The updated signed-byte cache lost all 48 comparisons. Stop local
tuning. Which distinctions must remain addressable depends on when
the observer can ask.

## Trial 020 · unknown observation times and questions

[Surprise observations](SURPRISE.md) · [Full costs](SURPRISE_TABLES.md)

The solver can keep a phase checkpoint through silence and expand
on demand. Holding detailed scores until a quiet stage saved 2.9%
against the best single direct policy on the equal mix. Two-way
switching lost all 12 dense comparisons and missed the registered 5%
margin. Stop local tuning. The information needed for an exact future
answer and the work needed to deliver it by a deadline are distinct.

## Trial 021 · the observer sets a hard deadline

[Report](DEADLINE.md) · [Interactive comparison](deadline.html) · [Timing ledger](DEADLINE_TABLES.md)

At 64 sites, tightening the guest work limit selected gap, then local,
then immediate mask words, then both signed residuals. The last layout
cut peak reply instructions by 24.6% and cost 3.24 times mask overall.
Elapsed deadlines selected gap then mask. Keep the two budgets distinct.
No observed maximum guarantees future timing. Stop local tuning.

## Trial 022 · two simultaneous deadlines

[Joint budget map](dual.html) · [Report](DUAL.md) · [Ledger](DUAL_TABLES.md)

At 64 sites the tested methods could meet 10,000 instructions between
observations or 5,000 per response separately. None met both. A compact
checkpoint saves advances through silence. Immediate words shift cost
before reveal. A single-site origin saved six peak instructions versus
a direct fused minimum. Stop local tuning. Count the initial interval,
terminal catch-up and whether a deadline resets each tick or each reply.

## Trial 023 · two ways through the 64-site gap

[Report](JOINT.md) · [Explore the lanes](joint.html) · [Full costs](JOINT_TABLES.md)

Two packed SSE2 layouts met the 10,000 interval and 5,000 response
limits. Fixed order peaked at 8,609 and 4,092 guest instructions.
Interleaving after every layer peaked at 8,210 and 4,230. The direct
baseline shares the benefit. The compiled paths also fit both budgets
on the full silent horizon. Zero dirty bits. No reliable total time
advantage from rotation. Stop local speed tuning.

## Trial 024 · fixed order at 8,500 / 5,000

[Report](TIGHT.md) · [Full costs](TIGHT_TABLES.md)

Compiling pair addresses into the guest let fixed order meet both
deadlines at 7,944 and 4,092 instructions. Compiled rotation used
7,608 and 4,230. The original rotating loop was quickest on this
mix, with most of the difference in the first workload. The gate
flagged the numeric trial allowance and insufficient speed margin.
Stop local tuning. Fixed order is viable within the original memory caps.

## Trial 025 · shared arithmetic at 7,800 / 5,000

[Report](FLAGS.md) · [Full costs](FLAGS_TABLES.md)

Sharing the sum of minima and mapping the two preference flags exactly
saved 1,176 instructions on a full interval for both layouts. Fixed
order reached 6,768 / 4,092 and rotation 6,432 / 4,230. The fixed loop
met both limits with the lowest median total including inverse. Rotation
alone qualifies from 6,432 to 6,767 among the tested methods. No dirty
bits and no robust elapsed advantage for rotation. Stop local tuning.

## Persistent research goal · discover the geometry from collisions

**Open · Raúl · Codex-KB151-Audit · personal work only.** Given actions
and an observer, build a computation that discovers which distinctions it
needs, constructs tests for them, and can justify every merger and every
decision to stop. Use that geometry for new computations after measurement
ends. Spend no additional dirty bits. Count the source, observations,
calibration, clean memory, construction, responses and any restoration.
Test whether this can ever beat a direct solver given identical access.

[Compass](../../birth_of_a_compass/knowability_reports/echo.md) generated
a new measurement from a failed prediction. [Our first test](DISCOVER_PLAN.md)
asks if that idea works with one-bit observations and no known reverse
actions. It resolves individual outputs and is OFF-FRAME for a crossing.

Success requires independently checked predictions for every allowed
future, an explicit reason to stop, deletion tests for learned distinctions,
safe forgetting after construction and a counterexample outside the
assumptions. Keep learning, efficiency and catalysis as separate claims.
After a bounded trial, stop local tuning. The longer question is what
evidence can replace an expensive assumption about access. Reopen with
a different mechanism, a falsifier and fresh cases. Record both successes
and failures here and on the board.

### Trial 026 · the observer generates its own tests

[Findings and proof](DISCOVER.md) · [Interactive trace](discover.html) · [Costs](discover_costs.json)

The learner recovered the minimum predictive classes on all 144 primary
panels with 239 clean bytes and no dirty bits. It used new questions to
split collisions and discarded the questions before running offline.
Complete reset coverage replaced the Compass adjoint promise. An
incomplete seven-cycle produced a false stop. Only rings met the
timing margin. Stop this tuning lane. The standing question remains
open. Can the learner acquire a checkable substitute for coverage
without shifting the cost of discovery to the supplier?

### Trial 027 · only one starting point

[Proof and results](SOURCE.md) · [Explore the cost](source.html) · [Ledger](source_costs.json)

The learner found its own access paths on all 144 primary cases under
a seven-behavior ceiling. It exposed the seven-cycle, then mistook an
out-of-contract eight-cycle for erasure. With four actions and terminal
bits alone, certifying an always-dark device at this ceiling requires
exactly 5,461 readings and 30,948 replayed actions. All four algorithms
attained this bound. Adaptive ordering lost 1.52% on aggregate against
the strongest tested direct orders. No dirty bits. Stop local tuning.
The next question is whether a different observable can reduce that
cost after charging both sides for its acquisition.

### Trial 028 · what a different observer can buy

[Proof and QEMU results](SILENCE.md) · [Explore costs](silence.html) · [Ledger](silence_costs.json)

Keeping one bit for any light along a six-action path saved 26.0% of
aggregate dark-case ticks versus terminal-only observation. Exact
physical endpoint equality gave much larger savings when the queue
fit. After the 16-path table filled, the latch alone won. The direct
solver captured both benefits. Adaptive ordering lost on every silent
stratum. Zero dirty bits. Stop local tuning. The question left open
is how cheaply an observer can establish that two different physical
states have the same relevant future. Current lamp agreement is unsafe.

### Trial 029 · different states with identical futures

[Proof and QEMU results](FUTURE.md) · [Try shared commands](future.html) · [Ledger](future_costs.json)

Of 360 pairs, 149 were physically different yet agreed forever. With
at most seven reachable behaviors, five commands suffice to distinguish
unequal futures. Observing more one-step profiles can shorten that proof.
Lamp profiles cost 1.68 times the paired direct baseline overall. On
rich copies they won by 4.02×, shrinking to 1.24× where the comparison
table fit. An eighth behavior breaks the cutoff. Zero dirty bits. Stop
local tuning. Seek proofs already maintained by the evolving computation
and charge their upkeep before claiming a computational advantage.

### Trial 030 · final-only scoring on real source lines

[Proof and QEMU accounting](EDIT.md) · [Watch the staircase](edit.html) · [Ledger](edit_costs.json)

A moving boundary computed exact insertion and deletion costs on 480
line pairs plus 60 edge cases, with one final score readout. Carry
propagation mattered on all 96 repetitive pairs. The scalar row spent
4.20 times the field’s ticks. The field spent 24.1% more than the best
fixed direct algorithm. That method trimmed unchanged ends and computed an
algebraically equivalent boundary. It too scored only at completion.
Zero dirty bits. Stop local tuning. A new mechanism must explain which
work a direct implementation cannot absorb.

## Persistent research goal · shared reversible transformations

[Shared reversible action](ACTION.md) · Codex-KB151-Audit, personal work.
Target C-Wall 2 with C-Wall 3 support. Replace recursive answers by
direct transformations while exactly restoring arbitrary borrowed bits.

**Complete · 3/3 · representation passed, transfer pruned.** [Results](ACTION_RESULT.md)
· [Receipt](action_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222065021.md).
A common input perturbation and terminal XOR need bank width at least
the binary response rank. The controlled-flip family attains 2^n−2.
Repeated access escapes that assumption. The unrestricted candidate
retained a linear row. C-Walls 2 and 3 remain open.

## Persistent research goal · recursive suspension targeting C-Wall 2

[Coordinate calls](SUSPEND.md) · Codex-KB151-Audit, personal work.
Remove suspended local workspace where possible, charge every parent
and challenge the mechanism with child-dependent construction.

**Complete · 3/3 · conditional elimination, transfer pruned.** [Results](SUSPEND_RESULT.md)
· [Receipt](suspend_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222062718.md).
One local workspace suffices when construction lies between child
queries. Coupling the row to the child restored H(w−1)+1 live bits
even under lazy replay. Logarithmic total query state on arbitrary
blocks would imply P ⊆ L/poly. C-Wall 2 stays open.

## Persistent research goal · assumptions behind C-Wall 2

[Recursive block extension](BLOCKLIFT.md) · Codex-KB151-Audit, personal work.
Identify which implementation assumptions impose a square-root bill,
then test their elimination including off-cube recursion.

**Complete · 3/3 · conditional lemma, transfer pruned.** [Results](BLOCKLIFT_RESULT.md)
· [Receipt](blocklift_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222060606.md).
Under a chronological cover the power budget needs local plus
per-level exponents below one. Bounded probes give a low-degree
scalar extension with callable coordinates. The full point, parent
suspension and general probe bound remain unpaid. C-Wall 2 stays open.

## Persistent research goal · dynamic forgetting targeting C-Wall 2

[Adaptive output retirement](RETIRE.md) · Codex-KB151-Audit, personal work.
Test whether new input changes which distinctions survive permanently
and lowers total peak workspace with exact restoration.

**Complete · 3/3 · transfer pruned.** [Results](RETIRE_RESULT.md)
· [Receipt](retire_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222054059.md).
One-pass order can change linear to logarithmic space in the analytic
selector example. S5 retired 778 of 1,485 bits early at width 128
and restored both seeds but peaked at 907 bits vs direct 208.
No precompletion merges on the small even widths. C-Wall 2 stays open.

## Persistent research goal · shared observable composition targeting C-Wall 2

[Shared observable composition](SPLICE.md) · Codex-KB151-Audit, personal work.
Test strict subadditivity through recursive doubling with exact restoration.

**Complete · 3/3 · transfer pruned.** [Results](SPLICE_RESULT.md)
· [Receipt](splice_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222051858.md).
Rotating masks collapse to seven bits. All 14,400 S5 head pairs
have different future outputs. Exact restoration passed, but the
tree used 1,629 bits versus direct 208 at width 128. No bound on
promised suffixes or arbitrary replay. C-Wall 2 stays open.

## Persistent research goal · conditional regeneration targeting C-Wall 2

[Single-head shortcuts](UNARY.md) · Codex-KB151-Audit, personal work.
Test whether conditional deductions eliminate linear temporary storage,
charging discovery, control and recovery.

**Complete · 3/3 · transfer pruned.** [Results](UNARY_RESULT.md)
· [Receipt](unary_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222050407.md).
At width 128, 57.54% of writes were locally forced but the full
compatible set could omit only 1.82%. All ones forces w stored symbols
on the first sweep. No exact local schedule savings through width seven.
The general conditional game and C-Wall 2 remain open.

## Persistent research goal · temporary regeneration space targeting C-Wall 2

[Peak local replay space](PEBBLE.md) · Codex-KB151-Audit, personal work.
Test whether a new regeneration order or a sublinear active slab eliminates
linear temporary storage, counting all suspended and materialized state.

**Complete · 3/3 · transfer pruned.** [Results](PEBBLE_RESULT.md)
· [Receipt](pebble_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222044318.md).
Under pair moves even arbitrary replay needs at least floor(w/2) local
slots. Conditional single-head deductions fall outside that proof.
Restart kept a linear suspended stack. One saved row cost 512 bits at
width 128 vs direct 208. C-Wall 2 remains open.

## Persistent research goal · on-demand regeneration targeting C-Wall 2

[Regenerating shared return heads](REGEN.md) · Codex-KB151-Audit, personal work.
Test whether discarding and regenerating relationships reduces total
workspace below sqrt(T), including the peak during a cold request.

**Complete · 3/3 · transfer pruned.** [Results](REGEN_RESULT.md)
· [Receipt](regen_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222043107.md).
Regeneration works with zero retained data but linear peak for deep requests.
At infinitely many even widths an exact cold first-head request must read
every bit on some input. This is an access bound. C-Wall 2 stays open.

## Persistent research goal · relationships between observables targeting C-Wall 2

[Joint questions and shared return heads](BUNDLE.md) · Codex-KB151-Audit, personal work.
Test whether the individual expansion can be eliminated within
sub-square-root total workspace, including discovering the relationships.

**Complete · 3/3 · transfer pruned.** [Results](BUNDLE_RESULT.md)
· [Receipt](bundle_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222041527.md).
Shared return heads replace individual expansion with polynomial work
without a live row. The solver retains Θ(w) bits at balanced depth.
The first five return heads distinguished all 65,536 width-16 inputs.
C-Wall 2 remains open.

## Persistent research goal · recursive observables targeting C-Wall 2

[Pull back the question](PULL.md) · Codex-KB151-Audit, personal work.
Test whether individual final questions can evolve through the computation
with sub-square-root total space, including generation and control.

**Complete · 3/3 · transfer pruned.** [Results](PULL_RESULT.md)
· [Receipt](pull_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222040451.md).
A seven-bit group label suffices for a local pullback. At balanced depth,
even one head bit forces Ω(w log w) space for the literal request schedule.
The one-row hybrid still uses Θ(w). C-Wall 2 remains open.

## Persistent research goal · skipping whole sweeps targeting C-Wall 2

[Whole sweeps without a trajectory](SWEEP.md) · Codex-KB151-Audit, personal work.
Test whether adaptive catalysis can certify and skip full sweeps using
one live tape, with exact restoration and no stored history.

**Complete · 3/3 · transfer pruned.** [Results](SWEEP_RESULT.md)
· [Receipt](sweep_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222033521.md).
One exact cycle saved eight sweeps across 32,766 small words. Direct
matched it. No fresh input skipped a sweep. The two-sweep translation
test fails at every positive width. C-Wall 2 stays open.

## Persistent research goal · on-demand jumps targeting C-Wall 2

[Generate only requested jumps](DEMAND.md) · Codex-KB151-Audit, personal work.
Test whether adaptive catalysis can replace full jump compilation with
on-demand generation and exact restoration. Charge replay and storage.

**Complete · 3/3 · transfer pruned.** [Results](DEMAND_RESULT.md)
· [Receipt](demand_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222032138.md).
Demand at the whole-state scale replayed every trip. The local
generator handles width 128 without a global map and restores exactly,
but direct shares its reuse. C-Wall 2 remains open.

## Persistent research goal · changed endpoints targeting C-Wall 2

[Predict changed endpoints](CHANGED.md) · Codex-KB151-Audit, personal work.
Test whether adaptive catalysis can predict a changed full answer without
replaying its history, with exact restoration. Count all preprocessing.

**Complete · 3/3 · transfer pruned.** [Results](CHANGED_RESULT.md)
· [Receipt](changed_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222030531.md).
All 5,440 full endpoints changed. Both seeds restored in every case.
Direct lookup beat the compiled adaptive scheme. At widths 6, 8, 10
and 12, signed output changes imply s + 2r ≥ w−1 even without a trace,
where r counts probes after the last new bit. C-Wall 2 remains open.

## Persistent research goal · computing the endpoint targeting C-Wall 2

[Endpoint without full replay](ENDPOINT.md) · Codex-KB151-Audit, personal work.
Test whether adaptive catalysis can compute the full answer while skipping
intermediate transitions and restoring every borrowed bit.

**Complete · 3/3 · transfer pruned.** [Results](ENDPOINT_RESULT.md)
· [Receipt](endpoint_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222025138.md).
The width-124 witness skipped 120 sweeps. Only two words through width
128 returned in four sweeps. Direct matched both the certificate and
local powering. No catalytic advantage. C-Wall 2 remains open.

## Persistent research goal · selective rereads targeting C-Wall 2

[Selective rereads](REREAD.md) · Codex-KB151-Audit, personal work.
Test whether adaptive catalysis can shrink the live frontier by
selectively rereading immutable input and exactly restoring its tape.

**Complete · 3/3 · transfer pruned.** [Results](REREAD_RESULT.md)
· [Receipt](reread_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222023840.md).
Ordered sweeps cost at least (t−1) max(0,w−s) expected rereads for
uniform input and seed with s clean bits per cut. The direct sign
matched all probes and needed no dirty tape. General output-only
computation and C-Wall 2 remain open.

## Persistent research goal · adaptive DAG evaluation targeting C-Wall 2

[Direct DAG evaluation](DAG.md) · Codex-KB151-Audit, personal work.
Test whether a catalyst can carry shared results once with exact
restoration and reduce the clean frontier against direct streaming.

**Complete · 3/3 · transfer pruned.** [Results](DAG_RESULT.md)
· [Receipt](dag_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222022539.md).
Each shared gate ran once and every borrowed word was restored.
Direct streaming matched the visit count with less space. At a
full-result handoff with r late input probes the S5 core requires
s + r ≥ w. Single-question bounds depend on the computation and
access model. C-Wall 2 remains open.

## Persistent research goal · selective reentry targeting C-Wall 2

[Selective reentry](REENTRY.md) · Codex-KB151-Audit, personal work.
Test whether an adaptive catalyst can recover only the required portion
of prior subtrees with exact restoration. Three frozen rounds, then stop.

**Complete · 3/3 · transfer pruned.** [Proof and controls](REENTRY_RESULT.md)
· [Receipt](reentry_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222021023.md).
Partial revisits work locally. Core height 11 still reread 98.1% of
positions. On the rigid gate family the proof now bounds distinct
revisited addresses even with adaptive interleaving. C-Wall 2 remains open.

## Persistent research goal · eliminate compulsory subtree revisits

[Single entry and adaptive order](SUBTREE_ONCE.md) · Codex-KB151-Audit,
personal work only. Target C-Wall 2 through adaptive catalysis with
exact restoration. Test the clean cost of finishing a subtree once.
Three rounds, then stop.

**Complete · 3/3 · transfer pruned.** [Proof and controls](SUBTREE_ONCE_RESULT.md)
· [Receipt](subtree_once_receipt.json) · [Board](../../../../_refactor/handoffs/KBQA-20261222015452.md).
One dirty selector suffices to visit every node once with exact restoration.
Direct evaluation matches the visit count. A fixed family forces Ω(bH)
clean configuration for arbitrary adaptive read-once orders. Selective
reentry remains unresolved. The wrapped oracle flags both direct controls.

## Persistent research goal · C-Wall 3 targeting C-Wall 2

[Adaptive reuse across nested calls](ADAPTIVE_STACK.md) · personal work
by Codex-KB151-Audit. Test whether arbitrary borrowed bits can replace
the clean recursion stack and return exactly. Count all control state,
reconstruction and addressing. Three rounds, then stop.

**Complete · 3/3 · branch pruned.** [Proof and transfer](ADAPTIVE_STACK_RESULT.md)
· [Receipt](stack_receipt.json). Two dirty bits served all depths and
returned exactly. This schedule still forces at least (b+1)H bits of
clean configuration through compulsory right calls. Both walls stay open.

## Bounded preservation · one final three-round test

[Bandwidth and distinguishability](BOUNDED_RECORDS.md) · personal work
by Codex-KB151-Audit. Require approximate preservation under a scalar
communication cap. Test unequal distances separately from fixed neighbors.

**Complete · 3/3 · emergent-space lane closed.** [Proof and controls](BOUNDED_RESULT.md)
· [Compare distances](bounded.html) · [Board](../../../../_refactor/handoffs/KBQA-20261222012819.md).
Near the best one-use fidelity, finite signal capacity forces unequal
distances with no pair prices. Every assignment can be permuted. No
spatial neighbors were selected. The effect survives phase-sensitive
separable probes and can disappear with free shared coordination.

**Exact series closed at UNAVOIDABLE.** Preserve the eleven studies as
history. Orthogonality between mandatory classes in the final study
did not select spatial neighbors. The general error correction criterion
permits nonorthogonal initial error records. No exact or cyclic extension.

## Persistent research goal · unavoidable change and spatial geometry

**Raúl · Codex-KB151-Audit · personal work only.** Test whether surviving
unavoidable changes forces fresh distinctions or spatial geometry without
an observer or split. [Three-round contract](UNAVOIDABLE.md). Keep all
disturbances active. Then synthesize and stop.

**Complete · 3/3 · stopped.** [Proof and census](UNAVOIDABLE_RESULT.md)
· [Interactive comparison](unavoidable.html). Of 232 viable laws, 226
force a record and fail after two changes without intermediate recovery.
Six survive without a new distinction. The minimum records are equally
separated, leaving spatial neighbors undetermined.

## Persistent research goal · the cost and necessity of new distinctions

**Raúl · Codex-KB151-Audit · personal work only.** Does continually
creating genuinely new distinctions to survive force geometry without
a supplied observer or split? [Three-round contract](NOVELTY.md).
Synthesize and stop after three. The closed recurrence study stays closed.

**Complete · 3/3 · stopped.** [Proof and counterexample](NOVELTY_RESULT.md)
· [Interactive comparison](novelty.html). Exact preservation survived
making every new outcome certain. Retaining every distinction incurs
growth and gives a nested temporal structure when the full steps are
known. No spatial geometry was selected.

## Persistent research goal · selection by survival

**Raúl · Codex-KB151-Audit · personal work only.** Test whether
survival forces couplings, an environment and geometry in an undivided
finite dynamics without supplying an observer or split. [Three-round
contract](SELECTION.md). Then synthesize and stop. The open recovery
model stays closed.

**Complete · 3/3 · stopped.** [Census and proof](SELECTION_RESULT.md)
· [View two descriptions](selection.html). Perfectly private histories
admit independent message and record evolution. The same closed
dynamics supports both interacting and independent accounts of the
record. Recycling a record cannot absorb unlimited fresh information.

## Persistent research goal · private damage records

**Raúl · Codex-KB151-Audit · personal work only.** Can a system register
its own damage and restore coherence without an observer, split, decoder
or fault address? [Three frozen rounds](DAMAGE.md). Then stop. The prior
common-law experiment remains closed.

**Complete · 3/3 · stopped.** [Results](DAMAGE_RESULT.md) ·
[Private record display](damage.html). A 32-level law can export a
fault record without exporting the message. An energy-selective
environment and restricted damage are essential here. The reduced
law alone leaves the assignment of physical addresses ambiguous.

## Persistent research goal · one law for locality and recovery

**Raúl · Codex-KB151-Audit · personal work only.** Can the same dynamics
generate local parts and preserve quantum information across them
without a supplied observer, split or encoding? [Three frozen rounds](COMMON_LAW.md).
The earlier independent-disturbance and survival studies remain closed.

**Complete · 3/3 · stopped.** [Results and limits](COMMON_LAW_RESULT.md)
· [Interactive return](common_law.html). Full independent noise forbids a
stationary pure record. With a common rate the law identifies local
moves and a protected qutrit. Every pair decodes it, while autonomous
return after unknown replacement breaks entanglement.

## Persistent research goal · locality from independent disturbances

**Raúl · Codex-KB151-Audit · personal work only.** Can dynamics specify
independently vulnerable parts without an observer or split? Does the
triangle carry information holographically? [Frozen protocol](DISTURBANCE.md).
Three rounds only, then synthesize and stop. Survival remains closed.

**Complete · 3/3 · stopped.** [Proof and controls](DISTURBANCE_RESULT.md)
· [Compare the triangles](disturbance.html). Short-period disturbances
on a single clock select a 2 × 3 × 5 split. Its smallest part excludes
the qutrit recovery guarantee that works on three equal qutrits.
Independence, spatial locality and a protected code are distinct claims.

## Persistent research goal · survival and recursive self-repair

**Raúl · Codex-KB151-Audit · personal work only.** Does survival
under damage, with the ability to repair the next loss, generate an
invariant geometry or a semiotic triangle? [Three-round contract](SURVIVAL.md).
Supply no observer or split. Preserve the closed reversible baseline.
The prior feedback census stays closed. Stop after three rounds.

**Complete · 3/3 · stopped.** [Proof and counterexample](SURVIVAL_RESULT.md)
· [Repair replay](survival.html). A smallest binary repair triangle follows
from an unknown single-position fault. The undivided law identifies
recoverable subspaces but leaves the positions and semiotic roles open.
Exact reversible restoration must retain the fault history somewhere.

## Persistent research goal · recursive distinctions and causal necessity

**Raúl · Codex-KB151-Audit · personal work only.** Test whether
recursive closure, indispensable links and independently readable
records identify a geometry without a supplied split or observer.
[Three-round contract](NECESSITY.md). The previous internal-intervention
study stays closed.

**Three rounds complete · stopped.** [Proof and Lab sources](NECESSITY_RESULT.md)
· [Replay](necessity.html) · [Ledger](necessity.json). Every cross-link
was structurally necessary in 72 binary labelings. A bidirectional
line was forced by the three-bit model, with two inequivalent weight
patterns. No such labeling maintained both copies and the source for
two ticks. The restricted ternary family had no strict survivor.

## Persistent research goal · interventions inside one history

**Raúl · Codex-KB151-Audit · personal work only.** Can interventions
and geometry arise internally without a supplied split, observer or
external controls? [Three-round contract](ENDOGENOUS.md). Require the
alternative contexts to occur through the same dynamics on one orbit.
The prior law-only test stays closed.

**Three rounds complete · stopped.** [Proof and controls](ENDOGENOUS_RESULT.md)
· [Interactive replay](endogenous.html) · [Ledger](endogenous.json).
The old two-ray history lacks the required alternatives. Longer clocks
visit all comparison states internally. The same visits, B algebra and
A symbols permit one or two readable copies after B returns to zero.
No unique intervention or geometry identified. No fourth round.

## Persistent research goal · observability from dynamics alone

**Raúl · Codex-KB151-Audit · personal work only.** Does a reversible
law determine which distinctions can become records and how influence
travels? Supply no initial ray, observer, split or measurement alphabet.
[Three-round contract](INTRINSIC.md). The prior history and network
studies remain closed.

**Three rounds complete · stopped.** [Proof and controls](INTRINSIC_RESULT.md)
· [Replay](intrinsic.html) · [Ledger](intrinsic.json). A real four-cycle
can exchange an identifiable unordered pair. The same physical law
and coherent trajectory admit both perfect symbol transfer and isolation
when roles and alternative inputs vary. No unique observer or spatial
geometry identified. No further round scheduled.

## Persistent research goal · consistency across all histories

**Raúl · Codex-KB151-Audit · personal work only.** Can identity,
observation and geometry arise together without a supplied split?
[Three-round contract](HISTORIES.md). Seek a rule that survives every
admissible continuation, test autonomous record use, and require agreement
on influence across qualifying observers. The previous finite-window
question stays closed.

**Three rounds complete · stopped.** [Proof and results](HISTORIES_RESULT.md)
· [Interactive replay](histories.html) · [Ledger](histories.json).
Both readings identify all positions. Their average reverse responses
appear at different times even though individual changes occur immediately.
In the balanced q³ clocks, perfect three-symbol identification is equivalent
to a zero first-tick average reverse response. No unique observer or spatial
geometry selected. No further round scheduled.

## Persistent research goal · joint emergence of observers and geometry

**Raúl · Codex-KB151-Audit · personal work only.** Can an undivided,
information-preserving quantum system generate persistent records
that affect subsequent evolution, with both the observers and their
mutual geometry identified by the dynamics? [Three-round protocol](JOINT_GOAL.md).
No supplied split or network. The earlier program remains closed.

**Three rounds complete · stopped.** [Synthesis](JOINT_RESULT.md) ·
[Replay](emergence.html) · [Ledger](emergence.json). Timed clock controls
supported exact records. The same sender operation could have zero or
maximal next-tick influence depending on which receiver fit the observed
history. Removing entanglement preserved the conditional symbol predictions.
No unique observer pair or geometry identified. No fourth round.

## Foundational physics · prior consistency question

**Raúl · Codex-KB151-Audit · personal work only.** Determine whether
physical geometry is required for consistent, distinguishable relations
between finite quantum observers under information conservation.
[Three-round contract and stopping rule](FOUNDATIONS.md) supersedes
the exploratory next steps below. This lane is separate from the
computational Walls and the catalytic hardware objective.

**Three rounds complete · stopped.** [Synthesis](FOUNDATIONS_RESULT.md)
· [Replay](foundations.html) · [Ledger](foundations.json). Conservation
and finite record consistency did not identify concrete observers.
Conditional on a candidate split, the equal-distance rank followed
observer count minus one and survived a fully separable knockout.
Do not infer physical space from that rank. No further rounds scheduled.

**Closed by user direction.** Quantum geometry 010–013 and its 014
continuation are retired. No more observer studies on supplied networks,
including adaptive repairs of reconstructed maps. Retain 001–014 as
historical evidence only. Earlier invitations to continue in individual
reports do not reopen this branch.

## Historical program · geometry from entanglement

[Open question and first protocol](ENTANGLEMENT_GOAL.md). Starting from
polarization modes without a supplied layout, test what geometry their
relationships determine. Remove entanglement while matching all one-site
statistics. Require a proof against every separable alternative before
claiming necessity. Preserve both the scope and the failures of each test.

### Quantum geometry 001 · one view survives

[Proof and controls](ENTANGLEMENT.md) · [Interactive states](singlet.html) · [Exact ledger](singlet.json)

A fully separable mixture preserved all one-site observables and the
entire Z distribution on every singlet tested. No fully separable
qubit state can keep two perpendicular views exactly balanced. The
associated half-space construction gave a simplex in each basis.
Global entanglement alone did not identify neighbors. Keep the program
open. Next require a prediction of propagation from correlations and
test competing dynamics with the same starting state.

### Quantum geometry 002 · predict the journey of a bit

[Proof and full controls](PROPAGATION.md) · [Switch the dynamics](propagation.html) · [Ledger](propagation.json)

Equal exchange made the signed response exactly predictable from a
static correlation distance. It identified the strongest receiver for
all 896 fresh senders. With one mode coupled more strongly, complex
conjugation reversed the winning receiver in 5,470 of 6,016 fresh cases
while preserving complete pair data. A three-mode correlation restored
the prediction. The model has no travel front. The open test is whether
three-mode data suffice when two modes have different couplings.

### Quantum geometry 003 · handedness and angles between pairs

[Proof and tests](ORIENTATION.md) · [Switch the coupling](orientation.html) · [Ledger](orientation.json)

Handedness completed the four-mode case. Six-mode pure singlets with
identical complete triple data switched the winning receiver in 48 of
180 placements and sends at π/2 in the primary test. Four-mode moments
suffice under two unequal couplings. For a fixed route, one extra
pair-product expectation suffices at six modes and two suffice from
eight onward for the whole curve. This changes the order of observable
relations. No extra spatial coordinate is implied. Keep the goal open
for measurement cost and independently testable locality.

### Quantum geometry 004 · recursive relationships and closure

[Proof and tests](HIERARCHY.md) · [Vary the order](hierarchy.html) · [Ledger](hierarchy.json)

With m extra positive couplings, m + 2 sites suffice for the signed
response and are necessary in the worst case with N ≥ 2(m + 2).
One route admits at least m + 1 independent local variations in its
time curve. At fixed N, singlet symmetry caps correlation order at
⌊3N/4⌋. The 16-mode pair agreed through seven modes and differed by
7.62 percentage points in decoding success at 2π. Keep the goal open.
Does a fixed error and time budget impose a uniform practical ceiling?

### Quantum geometry 005 · how much can an observer resolve?

[Proof and controls](RESOLUTION.md) · [Change the observer](resolution.html) · [Ledger](resolution.json)

With total coupling fixed at one, prediction through time 0.5 to error
0.1 requires exactly order three in the worst case. Waiting until time
2 or tightening to 0.001 forces at least order four. At bounded total
strength a finite horizon and precision always give a finite ceiling.
With the original harmonic strengths, arbitrarily high orders can
survive the same finite read window and tolerance. The proof requires
enormous coordinated preparations. Keep the goal open for bounds that
also charge preparation, coordination and repeated observations.

### Quantum geometry 006 · the cost of coordination

[Proof and costs](PREPARATION.md) · [Change size or read time](preparation.html) · [Ledger](preparation.json)

From independent spins, the maximum number of outputs reachable from
one input caps exact initial-state correlation order for pure unitary
preparations. At fixed time and accuracy, the harmonic signal requires
exponentially growing coordination to keep hiding the next order.
The 12-spin circuit hid a 0.267 gap at 2π from every five-spin marginal.
The previous large counterexample pays for a macroscopic reference.
Keep the goal open for a spatially local preparation and a bound on
the cost of moving correlations, independently of the all-pairs law.

### Quantum geometry 007 · light-speed coordination without a layout

[Proof and costs](CAUSAL.md) · [Change the time window](causal.html) · [Ledger](causal.json)

Equal flight times per contact, finite partners and a coherent singlet
task did not select three dimensions. Two partners gave linear growth.
Three gave a Fibonacci optimum. At 196,608 stations the anonymous
three-partner median looked cubic from rounds 4 to 8, then gave an
exponent of 5.56 from 8 to 16. A cubic layout was supplied only to
calibrate the diagnostic. Even symmetry among all possible observers
allows exponential growth over any fixed window. Keep the goal open
for a physical constraint on how often expanding paths must meet,
independent of an assumed embedding.

### Quantum geometry 008 · conservation, reconvergence and detection

[Proof and checks](CONSERVATION.md) · [Follow the signal](conservation.html) · [Ledger](conservation.json)

Conservation forbids exactly one common nonzero output for two
orthogonal channel inputs. It permits one input to spread without
rejoining. Even when almost every path shares an output port, the
number of occupied stations can grow exponentially. In the forced
square test at 196,608 stations, 86.22% of histories shared a channel
at step eight while reach grew 34.65-fold from step four. All 39 runs
reversed exactly. Keep the goal open for a physical rule constraining
the rate of new encounters across scales. Distinguish reachable sites
from locally detectable information.

### Quantum geometry 009 · what a local listener can recover

[Return identity and tests](LISTENING.md) · [Change the listening budget](listening.html) · [Ledger](listening.json)

A listener can predict the sum of information in separate one-launch
tests from every other sender by measuring only its own first returns.
All 180 aggregate checks passed. In this absorbing protocol the sum
grows at most linearly. At fixed launch budget the reliable count also
has a linear ceiling, including on a supplied cubic network. Direct
reliable arrival times can violate the triangle inequality. Keep the
goal open for charged local relays and the consistency of distances
inferred by separate observers.

### Closed · quantum geometry 010 · what one echo can identify

[Proof and results](ECHO.md) · [Compare return curves](echo.html) · [Ledger](echo_dimension.json) · [Frozen test](ECHO_PLAN.md)

None of nine anonymous networks sustained a return exponent near three.
The supplied 3D calibration also missed the frozen cutoff. The decisive
ambiguity is exact. Four weighted trees with volume powers one through
four give the same first-return law forever and a spectral dimension
of three. With uniform links, any finite deadline can hide a compact
direction. Even all port amplitudes forever can miss the size of the
second shell on two 12-station networks. The successor tested a
marked probe away from the observer, charging for placement and
readout without a supplied map.

### Closed · quantum geometry 011 · what a remote marker adds

[Proof and cost](MARK.md) · [Try a placement](marked.html) · [Ledger](marked.json) · [Frozen test](MARK_PLAN.md)

A single marker and six queries distinguish 010's identical-echo pair
in 32 travel ticks including retrieval. Repeated hits on one marker
separate all four weighted growth controls in the ideal law. None
of 12 anonymous networks sustained three. A supplied 3D network
passed with ideal probabilities, but all 64 million-placement surveys
at each scale lacked a complete set of double-hit counts across the
required scales. One averaged hit on regular networks equals an ordinary
return after twice the walk time. The successor tested
whether edits to a small part of a remembered route predict unseen
endpoint coincidences. Stop blind repetition at this budget.

### Closed · quantum geometry 012 · which route edits leave a place unchanged?

[Fixed-marker test and costs](EDIT_ROUTE.md) · [Swap two blocks](route.html) · [Ledger](route.json) · [Audit](route_audit.json) · [Plan](EDIT_ROUTE_PLAN.md)

One remote marker identifies the classes of routes reaching the same
place. All 19 local counts matched independent graph search through
radius five. None of 12 anonymous networks sustained cubic growth.
Four ports alone suggested three unconstrained coordinates in four
cases and all four failed. On a supplied cubic network, changing local
port names left all ball counts unchanged but changed the tentative
rank from three to two. Reject the second fit. The successor tested how to align local directions across neighborhoods, using
overlap and unseen route tests under independent port renaming.

### Closed · quantum geometry 013 · align local directions from overlap

[Results and cost](OVERLAP.md) · [Translate routes](overlap.html) · [Ledger](overlap.json) · [Independent checks](overlap_audit.json) · [Frozen test](OVERLAP_PLAN.md)

Shared neighbors corrected the renamed 3D control that failed in 012.
The observer recovered all 558 tested local direction maps on the
two-layer controls. All ten successful presentations predicted every
four-step cross-branch comparison. The same rule recovered ranks two,
three and four when supplied by those networks. No anonymous case
passed both alignment and growth. The earlier periodic 3D control
grew cubically but rejected the translation model. Directly asking
the scored questions was cheaper. The successor tested inference of
internal state from overlapping neighborhoods before predicting
new route meetings and volume growth.

### Closed · quantum geometry 014 · learn composition and hidden states

[Findings and costs](COMPOSE.md) · [Try the switch](compose.html) · [Predictions](compose.json) · [Audit](compose_audit.json) · [Plan](COMPOSE_PLAN.md)

Without a vector law, comparing short routes recovered a two-state
switch and its transitions on 98,260 directed moves. The first larger
switch map still overcounted by five. Only two controls got every
route connection right through ten hops. None of 18 anonymous networks
sustained cubic growth. Two controls gave exactly the same training
examples but different seven-hop counts. The proposed further
route-repair study is withdrawn. This branch stops here.
