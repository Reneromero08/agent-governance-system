# Wake | Exactly when to touch an unknown system

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim

Research-Gate: diagnostic sharp sample bounds, constructive twins and falsifiers

[Goal](GROWTH_TEST.md) · [Frozen test](WAKE_TEST.md) 2da605bb8 ·
[Learner](wake.py), [grader](audit_wake.py), [plant](wake_check.py)
and [counterexamples](wake_twins.py) 4fcad1760 · [Ledger](wake_stream.jsonl)
· [Transfer packet](wake.holo) · [Witnesses](wake_limits.json)

**The Compass recovered every future input response on 64 devices from
one uninterrupted trajectory per device. It chose the same experiments
as a much simpler adaptive rule.** The main mathematical finding is
how much feedback suffices. For exact scalar linear systems of order
at most D, with unknown initial state and one free initial reading,
the sharp worst-case move counts for universal prediction are

| Input selection | Necessary and sufficient | At D = 21 |
|---|---:|---:|
| Fixed in advance | 4D − 1 | 83 |
| Adaptive | 3D − 1 | 62 |
| Adaptive with just one unit pulse | 3D − 1 | 62 |

I derived the bounds. After the run I noticed the single pulse on
every trace and proved the timing rule. If the unloaded readings
have minimal linear recurrence order k, the **only** time for a single
pulse that guarantees the adaptive deadline on every device is

    t = D − 1 + k        (first input has index zero).

With no pulse yet, the first dependent window of D readings signals
when to act. Early intervention can destroy evidence of the original
motion. Late intervention can leave too little time for its effect to
emerge. This concerns a uniform guarantee over the whole class. Many
individual devices admit other successful schedules.

## What the Compass learned

[Harbor](harbor.md) received the possible-world transitions. Here the
learner saw only the initial reading, the upper bound D and the scalar
response after each of its own binary inputs. No simulation, state
labels, reset, or grades. The hidden state follows x' = Ax + Bu and
the reading is y = Cx. Coefficients are rational. I supplied linearity,
the full window, incremental elimination, the rule for adding a
coordinate when a prediction fails and the operations for composing
and inverting forecasts. The learner chose the inputs, feature
additions, stopping time, coefficients, predictive state and commands.

In the fourth device at D = 3 (random1), the readings were
−1, 2, −2, 2, −2, 3, −4, 4. The first two three-reading windows are
independent. The third is the negative of the second. The learner
fired at index 4. It revised its explanation four times and eventually
compiled a single register s with

    y' = s + u          s' = −s − 2u.

Starting at s = −4 it generated 3, 1, −5, −9, −6, 0 to deliver the
previously unseen target −1, −1, −5, 1, 2, 4 without further feedback.

The full model retains all linear laws consistent with its measurements.
The reduced explanation starts with only the current input. If a linear
combination of older projected rows reproduces a new row but predicts
the wrong output, subtract that combination on the omitted columns.
A nonzero residual points to a candidate missing coordinate. The learner
adds one and refits until the contradiction vanishes. It carries the
order in which it preferred coordinates through .holo. A nonzero
residual need not pick out a unique physical cause.

The learner iterates the unloaded shift on its newly learned forecast.
Each independent prediction of one more future reading becomes a state
coordinate. At dependence the coefficient vector supplies the closing
update. Superposition supplies the input gains. The verifier independently
closed the reachable linear span of the actual and compiled systems
together, checking both the terminal state and the response to an input.
Agreement there implies agreement on every finite future input sequence.
The rank of unloaded future readings over visited states equalled the
number of registers on each run. This bounds linear memory for predicting
from all those states. It gives no bit bound or nonlinear lower bound.

The first nonzero response to a unit input fixes the earliest lead.
At that lead each next control cancels the free forecast and sets the
desired output by division by the first gain. Commands are exact
rationals with no amplitude limit. All 47 responsive devices hit all
six targets at the earliest lead. On 17 devices the verifier confirmed
every input had zero effect. There is no claim of control there.

## Why the adaptive learner stops safely

Write E for forward shift. By the characteristic polynomial of A, a
linear law of order D exists, padding a lower order if necessary,

    P(E)y = R(E)u,     P monic of degree D,     deg R < D.

Conversely every such pair has a realization with D rational coordinates.
Use the next D unloaded outputs as state. Shift and fill the final
coordinate by the homogeneous recurrence. Set the input column by
matching the first D impulse coefficients in order, a triangular system
with unit diagonal. For a specified input prefix, subtract the forced
response from any first D readings to set the initial state. The
[plant constructor](wake_twins.py) implements this argument.

After D−1 warmup moves, a paid row consists of D readings through time
t and D inputs through the chosen u at t. Its label is y at t+1.
There are 2D columns. An input is uncertain exactly when its row lies
outside the span of paid rows. A linear functional vanishing on that
span but nonzero there produces two compatible next-reading laws.

At a stop both possible rows are in the span. Their difference gives
the unit vector in the newest input slot. Advancing any earlier paid
row and inserting zero gives the next row minus its input contribution.
For the last row the result is covered by the stop test. Thus the
zero-input advance maps every generator into the span. Linearity and
the input vector keep every future row inside it. All fitting laws
agree there. Each acquisition strictly increased rank, so at most 2D
paid rows follow warmup.

For necessity, run any adaptive policy for 3D−2 moves against the
pure delay E^D y = u from silence. There are only 2D−1 equations on
the 2D free coefficients. Take a nonzero homogeneous solution (p,r)
with each polynomial of degree below D. The law

    (E^D − p(E)) y = (1 + r(E)) u

agrees through the paid prefix, so the policy makes the same choices.
Equal impulse responses would require p + E^D r = 0, impossible by
the disjoint degrees. Some future input distinguishes them. The
constructed rival may have a different initial state, as allowed.

## Why a fixed tape costs D more

For sufficiency take 2D unloaded readings, then fire at input index
2D−1 and observe 2D further readings. Two candidate unloaded responses
that match for 2D samples agree forever by the product recurrence of
order 2D. Subtract the known free motion. The same argument on the
first 2D impulse coefficients determines the entire impulse response.

For necessity fix any tape of length 4D−2. Its 2D−1 consecutive windows
of width 2D admit a nonzero annihilating filter R of length 2D.
Write R = E^D (B − C) − B with B,C of degree below D, using its low
and high halves. Take two systems

    E^D x = B(E)u        (E^D − 1)y = C(E)u.

Give both the same first D readings from (B − C)(E)u. Their next D
readings agree. The difference satisfies

    (E^(2D) − E^D)(x − y) = R(E)u.

By construction the right side vanishes for every available window.
The readings coincide through the deadline, yet R nonzero makes the
input responses different. This adversary can choose initial conditions
after seeing the prescribed schedule. The fixed schedule has no access
to the unknown initial condition when choosing inputs.

The audit checked all 1,092 binary tapes at D = 1, 2, 3. It also
challenged each pure delay trace, first shortened for the adaptive
test and then extended with zeros for the fixed test. Each pair
agreed on the observed prefix and disagreed on a concrete future.

## Why the 572 edits could never affect this policy

Before the first pulse, a row for input one is always novel and the
reduced model also retains that input. It cannot regard one as certain.
The zero-first rule therefore waits until the first dependent unloaded
window. If that window is the kth after the initial one, its end time
is D−1+k. These windows have rank k, the minimal free recurrence order.
Indeed a dependence giving k consecutive shifts determines a recurrence
once the residual vanishes for D successive readings. That residual
itself obeys the order-D law. Conversely an order-k recurrence gives
the window dependence.

At that instant the one row adds precisely the missing input direction
because its zero counterpart is already spanned. The direction stays
in both full and projected spans. From then on both actions have
identical novelty and equal predicted certainty status. Every later
input in calibration is zero. Archive ordering and feature selection
have **no way** to change the actuation sequence on this class.

### Why the pulse time is forced even for a different one-pulse policy

Fix any free sequence f of minimal order k, including k = 0 for silence.
Set T = D−1+k. A policy seeing f until it fires cannot know which
actuator it has.

* **Earlier than T.** There is another order-at-most-D sequence g
  agreeing up to but excluding index T and differing at T. For k > 0,
  the first k length-D windows are independent. Choose a new order-D
  recurrence giving the same first k−1 next readings and changing the
  kth by one. For silence put the first nonzero reading at D−1.
  Realize each free sequence on its own system. For a pulse at t < T
  choose each input column as minus its free state at t+1. The pulse
  lands both plants at zero. Every later unpaid response to zero
  remains identical. A further pulse would expose different impulse
  tails, but the calibration allowance has been spent.
* **Later than T.** Let F be the monic minimal recurrence of f. For
  k < D use denominators F E^(D−k) and F (E^(D−k) − 1) and numerator
  one on both. Their free responses can both equal f. Their transfers
  first differ at lag 2D−k, by subtracting the two fractions. At k = D
  use denominator F and numerators one and zero. A late pulse cannot
  reach this first difference by 3D−1. Never firing also fails.

The [post-run clock test](wake_clock.py) independently recovered the
firing time on every trace and constructed both adversaries. It checked
745 early and 631 late or absent choices on those free responses,
plus 1,198 early and 1,266 late or absent choices on examples covering
all 68 order/bound pairs. [Witness counts](wake_clock.json). Each
k = 1..D can occur by a lone free output at index k−1. Thus a
universally successful one-pulse method must allow all D+1 timings.
This uniqueness claim has no force on policies permitted several pulses.

[Five Lean lemmas](Wake.lean) cover span preservation, all future
steps, agreement on a span, the fixed-tape equality induction for
integer-scaled filtered sequences, and the deadline arithmetic.
[FormalGen](wake_proof.py) rejected a changed timing conclusion.
Existence, realization, rank, transfer and minimality arguments above
remain mathematical arguments outside the kernel.

## Bill, transfer and stop

| Policy | Calibration moves | Changed coordinates | Sensor bytes | CPU s |
|---|---:|---:|---:|---:|
| Persistent | 1,295 | 572 | 9,951 | 5.237 |
| Cold | 1,295 | 517 | 9,951 | 5.269 |
| Direct adaptive rank | 1,295 | 0 | 9,951 | 1.519 |
| Fixed impulse, full horizon | 1,856 | 0 | 18,052 | 2.408 |

Each arm had 64 free initial readings, 64 calibration pulses and 344
deployment moves. Sensor bytes count decimal readings moved through
restored occupied bytes, excluding initial readings. Live commands
used numerators up to 166 bits. The live models held 384 rational
state coordinates in total. Replaying the early pure-delay schedule at
each bound reached the same rank on 62 of 64 devices by the adaptive
deadline. It fell short only on two D = 1 devices. Worst-case guarantees
and savings on this suite are separate questions.

The archive changed edits on 33 devices. All live, cold and direct
input sequences and final machine records agreed. Archive transport
added 116,383 bytes cumulatively, 3,248 peak and 0.025 CPU seconds.
Audit took 2.421 and twins 1.000 CPU seconds on record. Peak process
RSS was 420,704 KiB. CPU observations include steering in each arm
and exclude some serialization, device generation and the extra replay
rank check. No speed advantage is claimed.

**Zero irreplaceable inventions.** The Compass learned a transition
rule with no supplied diagram. The proof also closes off a tempting
explanation of its success. The history span alone forced the experiment.
The wrong-order control exposed the cost of the prior. With D = 1 a
silent two-step delay fooled the learner immediately after it stopped.

Stop this panel. The next useful test would give the learner two
actions that are both uncertain yet preserve different future access.
Then a learned model of what survives could change the intervention
even with a direct rank planner available. Do not tune this single-input
policy on these devices.

```sh
python3 -B -W error audit_wake.py check
python3 -B -W error wake_clock.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B wake_proof.py
```
