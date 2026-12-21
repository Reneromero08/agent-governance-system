# Slope | An observer can learn exactly and lose the ability to notice it is wrong

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B audit_slope.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim

Research-Gate: diagnostic access theorem, complete four-switch census and failure under violated assumptions

[Objective](GROWTH_TEST.md) · [Frozen protocol](SLOPE_TEST.md) · [Duel](duel.md)

**The Compass requested a four-switch experiment that exposed Duel's
missed alarm.** It learned the alarm exactly, generated a five-setting
audit and used the audit to detect a subsequent change. The same
learner reached the minimum necessary simultaneous activation width
on every four-switch controller within the hypothesis class.

**Every one of the 63,366 four-switch functions outside that class
fooled the fresh learner.** It gave a definite, wrong answer each time.
This is a structural consequence of asking exclusively about things
its model admits it does not know.

## Reopening the old failure

The [old transcript](duel_broken.json) contains eleven settings using
only zero and one. None contradict the archived predictor. The new
sensor reports whether the actual response disagrees with that
predictor. We restrict the sensor domain to binary settings. Each
switch can raise the alarm or suppress it, with a consistent direction
across settings. The direction can differ by switch and an irrelevant
switch can have either direction. This assumption is called unateness.

The [learner](slope.py) inferred what it could, then bought readings
at masks 7, 11, 13 and 14. All were quiet. Two compatible explanations
remained, silence everywhere and a trigger requiring all four switches.
The learner requested mask 15 and saw a disagreement. The four quiet
readings and the positive one force all four directions. It kept
exactly those five readings to test a replacement service.

| Service in sequence | New readings | Cold readings | First rejected expectation |
|---|---:|---:|---|
| Old failure with eleven inherited answers | 5 | 5 | None |
| Same device again | 5 | 16 | None |
| Return to ordinary addition | 16 | 16 | Mask 15 |
| Fault returns | 16 | 16 | Mask 15 |

The learner determined when to request access, discovered directions,
propagated consequences, compiled the successor tests and replaced
invalid expectations. I supplied the unate hypothesis class, the rules
for induction, closure and audit construction, a programmable activation
interface and the option to pay for wider interventions. The old
three-sensor instrument could not answer the new question. No conclusion
about the entire ternary input space follows.

## What forces the width

Width is the number of switches on in one experiment. It differs from
the total number of experiments. Consider a particular unate alarm.
Order each relevant switch so increasing it cannot decrease the alarm.
Leave irrelevant coordinates incomparable. Within each fixed assignment
to irrelevant coordinates, take every minimal positive and maximal
negative point. Call the union B.

**The minimum peak width for exact identification on this alarm is
the maximum width of a point in B**, even without advance knowledge
of the directions. This is an instance bound for learners correct
on every unate target.

1. A single answer can change while preserving unateness exactly at
   points in B. At a minimal positive choose directions on the irrelevant
   switches that put this point lowest on those axes. Removing the
   positive then preserves monotonicity. Reverse the argument at maximal
   negatives. Away from B there is an adjacent same-color point in the
   relevant direction. A flip reverses that edge while leaving an
   existing strict edge of the original direction intact. Thus each
   member of B is individually mandatory. Even adaptive replanning
   cannot distinguish the one-point alternative without asking there.
2. Every relevant direction has a sensitive edge inside the ball of
   that width. Start with any such edge. Descend from its positive end
   to a minimal positive p and ascend from its negative end to a maximal
   negative b. They still differ on the selected axis. On all other
   axes their physical bitwise intersection lies between them in signed
   order. Give this intersection the selected bit of p and then b.
   The two resulting points inherit the positive and negative colors
   respectively. Each uses only switches on in its own boundary point.
3. That ball therefore supplies all relevant directions and B itself.
   Monotone propagation fills the cube. The learner always takes a
   least-width unresolved setting. Once every cheaper answer has been
   measured or deduced, it can use the same argument without buying
   every setting. It cannot pass the necessary width on a fresh device.
   Auditing a different device first need not preserve the bound,
   although no overshoot occurred here.

If k switches are irrelevant, B repeats the relevant boundary across
all 2^k settings of those switches. A constant or single-literal
controller needs every point under this unknown-sign contract. A
simpler formula can therefore be more costly to certify. In contrast,
ordinary OR on four switches needs only the zero mask and four singles.

## The reason an uncertainty-only policy cannot check its premise

At a fresh start, order settings by weight then numeric mask. Just
before each new reading, all earlier settings have known colors.
They are closed under clearing switches. Any observed strict edge
forces that axis's direction. Every other axis is still free on this
prefix. To see why, connect comparable measured points by clearing
switches to their physical intersection and adding the remaining
ones. The path stays in the prefix and is increasing in the chosen
signed order. No edge along it can decrease the color.

For the next unresolved x, put x lowest on every free axis to allow
answer zero. A prior positive below x would agree with it on those
axes and would have forced its color already. To allow answer one,
put x highest on those axes and argue dually. In either case extending
the positives upward gives a full compatible function. At each rise in
width the [independent checker](slope_check.py) constructs both worlds
and checks every cheaper setting. This argument concerns a fresh
uncertainty-driven run. The successor audit deliberately asks about
expected answers and can reject them.

Hence either reply to every fresh question has an in-class explanation.
At termination the model may be wrong but its transcript is consistent.
For example, truth integer 6 turns on only at masks 1 and 2. The learner
inferred truth integer 14, also positive at 3. It never asked about 3.
The two separate switches each looked positive on their own. Activating
them jointly contradicts that conclusion.

There is a useful counting check. A deterministic run ending after m
distinct readings on a four-switch controller leaves 2^(16−m) complete
Boolean tables with exactly that path. The [post-run audit](slope_limits.py)
enumerated these sets independently. They are disjoint, cover all
65,536 tables and each contains exactly one unate function. Any single
unasked answer could be an undetected change. Detecting every arbitrary
change in the worst case would require all the unasked settings.

## What transferred

The complete census contained 2,170 unate functions. Their minimum
widths were 1 for two functions, 2 for 158, 3 for 1,102 and 4 for
908. Denying width above three settled exactly 1,262. The 7,208
width increases across this census were checked against paired
extensions. These are access decisions, not independent inventions.

The instrument starts with B. It tries to reconstruct the reference
from those readings alone, adding a sensitive edge for an unresolved
direction when needed. Every generated instrument ruled out all
2,169 other unate tables. For 1,882 references B sufficed. On the
remaining 288, some other function agreed on B. One extra setting
could exclude all remaining alternatives in each of those cases.
The learner used one on 252 and two on 36. Its rule does not minimize
the number of readings. A simple instrument adding a witness for
every relevant sign also works.

| Set | Learned with prior audit | Fresh | Full lookup | Mandatory points | Generated audit | Explicit edge per sign plus B |
|---|---:|---:|---:|---:|---:|---:|
| 2,170 independent four-switch cases | 26,672 | 26,672 | 34,720 | 14,528 | 14,852 | 17,790 |
| 45 larger services | 26,246 | 29,334 | 71,040 | 23,094 | 23,162 | 23,310 |
| Of those, 18 immediate repeats | 4,477 | 7,563 | 28,416 | 4,443 | 4,477 | 4,551 |
| Of those, 24 changed services | 19,487 | 19,489 | 37,888 | 16,613 | 16,647 | 16,721 |

The larger lines also have three initial services. Nearly all the
difference arose on repeats. One changed service required 467 readings
with the prior audit and 466 cold. All three larger lines ended with
a literal and two constants, which each exhausted the grid. Disabling
signed inference leaves independent point values and reduces to full
lookup. The frozen procedure stores exponentially sized bitsets. It
pays no less for an observation because it was generated by a proof.

On this finite run, live learning used 0.302 CPU seconds, packet
processing 0.571, cold 0.418, setup 0.239, capped control 0.113,
direct lookup 0.043, verification 1.386, outside-class tests 1.545
and archive 0.035. Peak process RSS was 420,704 KiB on record and
69,532 KiB on replay. Cumulative serialized packet sizes were
3,770,079 bytes. The final packet was 41,222 bytes. Probes use a
software byte disturbed and restored by XOR. No speed or hardware
claim. Each independent census item and each new arity starts fresh.

## Verification and decision

[Protocol](SLOPE_TEST.md) at 8311101e5 and [driver](audit_slope.py)
at a233e7699. See the [record](slope_stream.json), [last instrument](slope.holo)
and [out-of-class outcome](slope_outside.json). From this directory run

```sh
python3 -B -W error audit_slope.py check
python3 -B -W error slope_check.py
python3 -B -W error slope_limits.py
python3 -B -W error slope_proof.py
```

[FormalGen](slope_proof.py) rejected a changed conclusion. The Lean
kernel verified [five components](Slope.lean) for extending consistent
colors, mandatory measurements, signed comparisons, edge transport
given the endpoint inequalities, and blindness when both replies
remain viable. The cube-specific arguments and Python program are
separate from those kernel checks.

**Stop treating uncertainty reduction as a self-test.** The next
question is whether the Compass can turn a deduction into a challenge
to its own rules. When a predicted answer fails, the proof supplies
a new set of possible experiments. Trace the wrong consequence to a
failed premise or a violated rule, then test whether the resulting
change of representation survives on fresh services.
