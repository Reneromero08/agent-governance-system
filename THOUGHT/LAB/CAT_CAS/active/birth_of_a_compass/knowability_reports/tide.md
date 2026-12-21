# Tide | When verifying a saving costs the entire saving

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_tide.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic delayed-intervention theorem and negative transfer result

[Protocol](TIDE_TEST.md) 17d9e985b · [Source](audit_tide.py) d6713b50a ·
[Record](tide_stream.json) · [Memory](tide.holo) · [Previous result](briar_unique.md)

**The Compass generated the useful experiment and picked a different
one.** On 944 fresh requests it spent 1,948 readings, exactly the cost
of waiting. A hand-derived experiment with a learned decision to keep
it spent 1,839. All forecasts were correct. No autonomous strategy gain
or new irreplaceable capability chain is claimed.

On the largest busy installation that early experiment cut 190 readings
to 128. Buying it late still cost 190. The successful controller's own
evidence was also compatible with a world where it saved nothing.
Under the broad process contract, **certifying the 62-reading saving
on this installation requires exactly 62 extra readings**. This
post-run result is about auditing the avoided expense. Forecast
correctness was already certified.

## A calibration mistake worth keeping

A service returns one step F(X) from any set of active handles.
It only adds handles and preserves inclusion. Incoming jobs ask where
the process settles from a given start. [Briar](briar.md) supplies the
unique next question that minimizes current readings in all compatible
worlds. One paid departure followed by Briar risks one extra reading.
Earlier experiments remain available within the installation.

The [learner](tide.py) reviewed its first completed installation per
anonymous fleet. It sought an experiment that could advance an earlier
job and settle a later stability question at once. The test used an
answer compatible with the entire paid record. It then tried one
generated rule on another installation, keeping it only if the whole
bill fell. We supplied the opportunity criterion, Boolean grammar over
three sets, tie order, one trial, billing rule and stable fleet identity.
The learner selected a past occasion, synthesized questions, chose a
trigger and accepted or rejected the resulting rule. It never saw the
process type, physical labels of other sites or future requests.

On both busy and coupled calibration sites the first two programs
tied. Table 12 selected the two newly active bits. Table 72 retained
the starting bit and selected the newly active bit seen in earlier
jobs. Both admitted a favorable reply. Numerical order chose 12.
It paid for one later check early, saved nothing overall and was
discarded. In fact all readings made by the learner on these two
families were compatible with either dynamics, including the trial.
The two fleets require different choices to minimize the bill.
The direct control supplied the split underlying table 72, tried it
after seeing demand for new stable singletons, and applied the same
retention rule.

On the random fleet the learner kept table 4 because the second
installation cost 16 against the first one's 18. Waiting on that
same second installation also cost 16. The learner credited a
cross-site difference to its own action. The direct learner made the
same error on that fleet.

## What transferred

Four fleets, two small installations each for discovery and trial,
four larger installations each for frozen transfer. The last pass
swapped busy and quiet demand without notice. Every full arm answered
1,140 requests on 28 sites. Every paid answer passed through a
nonzero XOR loan with restoration. An independent saturation check
verified every terminal state and both extremal maps agreed on
every forecast at its actual submission time.

| New sites | Busy | Coupled | Quiet | Random | Total |
|---|---:|---:|---:|---:|---:|
| Generated | 352 | 352 | 236 | 1,008 | 1,948 |
| Wait | 352 | 352 | 236 | 1,008 | 1,948 |
| Supplied split, retained by bill | 240 | 352 | 236 | 1,011 | 1,839 |
| Always split | 240 | 356 | 240 | 1,011 | 1,847 |
| Rotated learner records | 352 | 352 | 236 | 1,008 | 1,948 |

Rotating records fired no matching trigger. That control does not
isolate the effect of executing the wrong experiment. The random
learner's four differences from waiting were 0, +1, −2, +1. On the
65-handle case the departure in job 3 changed several subsequent
experiments and removed one reading each on jobs 48 and 54. On
129 handles the departure lost one. The shift cost the direct learner
211 against 209 for waiting and 198 for always splitting. A frozen
decision can miss a reversal of demand.

| Arm | Acquisition | Fresh | Shift | Total | Total wire bits | Execution CPU s |
|---|---:|---:|---:|---:|---:|---:|
| Generated | 104 | 1,948 | 210 | 2,262 | 396,396 | 10.791 |
| Wait | 104 | 1,948 | 209 | 2,261 | 396,266 | 10.635 |
| Direct | 102 | 1,839 | 211 | 2,152 | 375,560 | 10.554 |
| Always | 102 | 1,847 | 198 | 2,147 | 375,678 | 10.672 |
| Rotated, after trial | – | 1,948 | 209 | 2,157 | 393,978 | 10.698 |
| Delayed, structured after trial | – | 948 | 125 | 1,073 | 182,786 | 3.995 |

Each direction uses n bits per reading. No repeated calls hit the
meter cache. Acquisition is included above. Synthesis added 0.0012
CPU seconds and direct retention 0.000034. Combined memory transfers
used 62,819 bytes across 16 reloads, final .holo 6,117 bytes plus
the existing 1,610-byte Briar policy. Archival took 0.011 CPU s,
checks 4.144. Full record pass after imports took 61.55 CPU s.
Reported peak RSS was 420,704 KiB on record and 47,036 KiB on replay.
Timings are process observations. The two small sites have equal
width but independently drawn random rules and jobs.

## Why the phase difference matters

This is a constructed stress family. Each level i has handles vᵢ and
wᵢ. There is also a starting handle g. First the controller certifies
the d−1 pairs {vᵢ,wᵢ₊₁} as stable with one reading each. Then it
forecasts from {g}. Later it receives the d−1 singleton jobs {vᵢ}.
In the quiet family later jobs repeat the pairs instead. Fix the same
paid initial log for all timing comparisons.

With g active both tracks start together and normally propagate one
level per step. Two v handles i < j together activate wᵢ₊₁, even
without g. In the coupled case g and vᵢ also release wᵢ₊₁ and
advancing v needs the corresponding w. This changes what experiments
can do between synchronized states while preserving the standard run.

Write Aᵢ for g plus both tracks through level i, with A₀ = {g}.
Write Bᵢ for Aᵢ plus vᵢ₊₁ and B_d for the full set. In the open case

    F(Aᵢ) = Aᵢ₊₁        F(Bᵢ) = Bᵢ₊₁       for 0 ≤ i < d.

Waiting uses A₀ through A_(d−1). After A₀, the early control
instead tries B₀. This single intervention moves the remaining
questions to the second track of states. Each B_(i−1) contains vᵢ
and its reply lacks wᵢ₊₁. Combined with the old stable pair this
proves vᵢ alone is stable. The new phase pays for all d−1 later
jobs. With initial pairs included the bill is 2d against 3d−2.
Buying B₀ after the synchronized job covers only one future job.

### Why unrestricted later replanning cannot rescue waiting

A singleton certificate must include a probe containing vᵢ with
a reply lacking wᵢ₊₁. Otherwise adding wᵢ₊₁ to every result above
that singleton preserves all receipts and changes the answer.
No probe does this for two indices because of the two-v rule.

Any exact certificate for the spark must reach full by propagating
paid facts forward from g. Otherwise the least compatible map stops
early. Order its useful facts by application, even if bought in another
order. No application can increase the largest level reached by more
than one. A certificate of d readings must introduce both vᵢ and wᵢ
at step i. The v chain needs every predecessor. For w, a collision
cannot produce wᵢ on time since it needs a v at level i or later
before step i. Working back from w_d forces the whole w chain.

Consequently a d-reading certificate never covers a singleton gap.
At step i+1 it must release wᵢ₊₁. Later, if it includes vᵢ it also
needs a higher v to advance, triggering the same w. Earlier it cannot
include vᵢ. So **every** shortest current certificate leaves d−1
separate obligations. Even a planner with hindsight and arbitrary new
questions must pay them. A longer spark proof costs at least d+1,
attained by the split including all later obligations. In the coupled
case every useful spark probe requires g and cannot cover any singleton
gap, so the total minimum stays 3d−2. This proof concerns full
certification under the broad promise, with bills measured on these
plants. If the controller were told the hidden equations it could
simulate them for free.

The [independent search](tide_check.py) reduces any certificate to
a sequence growing the proved set plus residual singleton tests.
It examined every eligible subset at each reached state through five
levels, and all short candidate batches at two. For d = 2,3,4,5 the
joint minima after setup were 3,4,5,6 open and 3,5,7,9 coupled.
The minimum spark length was d and every shortest version left d−1.

## The price of proving a counterfactual

This separate deduction uses only the early control's paid log when
defining the alternative worlds. The auditor has the waiting log to
score them. The comparison here is the bill of the fixed Briar
waiting policy on the same requests. It must be valid for all
extensive monotone processes still compatible with the early log.

For each i from 1 through d−2, remove wᵢ₊₁ from outputs on inputs
contained in Aᵢ. This preserves growth and monotonicity and changes
no early receipt. On the actual open process it changes exactly the
queries inside Aᵢ containing both g and wᵢ. Those sets of queries
are pairwise disjoint.

In alternative i the waiting controller follows the usual path until
Aᵢ, then receives Bᵢ and continues in the shifted phase. It pays
one more spark reading and needs only the first i−1 singleton probes.
The early controller now saves only i−1. To certify even k readings
saved, for 1 ≤ k ≤ d−2, the auditor must rule out the first k
alternatives. That requires at least k new readings on the actual
process, including for adaptive auditors.

For full credit this bound is tight. Buy A₁ through A_(d−2).
The last missing reply at A_(d−1) lies between B_(d−1) and full.
If full, the original bill follows. Otherwise one additional spark
step is needed but it certifies the last singleton. The total is
unchanged. The d−2 additional readings prove the entire d−2 saving.
No claim about statistical estimation across independent sites follows.

## A diagnostic built from the learner's own rules

After the frozen experiment I added a [counterfactual check](tide_credit.py).
It reloads Briar's learned one-step rules and replays waiting in two
compatible processes generated from a controller's own paid log.
If the two comparisons disagree on gain, tie or loss, it returns the
first unmeasured question whose replies would separate those worlds.
It does not spend that reading. Agreement leaves the test inconclusive.
Those processes bound individual answers, but their policy costs need
not bound all possible bills.

On the 129-handle random site, the learner paid 663. Its own readings
allow waiting to cost 664 or 662. The auditor observed 662. On the
busy site with 64 levels, the direct controller paid 128. The same
diagnostic returned possible waiting bills 128 and 129, while the
actual waiting bill was 190. The two possibilities already refute a
guarantee of saving anything. The diagnostic also flagged the false
calibration credit. It is a post-run instrument I built. The learner
did not use it to select its strategy.

## Reproduction

    python3 -B audit_tide.py check
    python3 -B tide_credit.py
    "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B tide_proof.py

[Lean](Tide.lean) and the [FormalGen lock](tide_proof.py) verified
five supporting lemmas covering the hidden alternatives, their support,
disjoint layers, the collision rule and the general adaptive audit
lower bound. The full plant and policy calculations are mathematical
arguments with executable checks. They are outside those kernel proofs.

Stop on this panel. The unresolved capability is to distinguish the
value of two rival strategies when their own choice hides the control.
A fresh test should let the learner allocate trials across installations
before seeing outcomes, and compare with a simple randomized control
that gets the same opportunities and pays the same costs.
