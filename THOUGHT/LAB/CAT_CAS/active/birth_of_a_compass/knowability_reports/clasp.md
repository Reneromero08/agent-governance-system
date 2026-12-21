# Clasp | When does feedback change what can be built?

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B audit_clasp.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic exact decision theorem, exhaustive checks and post-run extension

[Goal](GROWTH_TEST.md) · [Protocol](CLASP_TEST.md) 83e578c22 ·
[Constructor](clasp.py), [driver](audit_clasp.py) and [independent oracle](clasp_check.py)
2cbe17d02 · [Cases](clasp_cases.json) · [Language](clasp.holo)

**A 63-reading path needed no adaptive questions. A different problem
needing just three replies did.** The distinction is whether new evidence
only narrows the possible modes or also changes which measurement can
be made within the remaining budget. Neither depth measures autonomous
invention by itself.

## What the learner actually did

The [Folio library](folio.md) cost 68 prior sheet executions. No new
operator readings here. The deployment may install one recovered
four-port cell, used repeatedly, with fan-out and repeated wires.
No constant sources. Monotonicity and agreement on unanimous inputs are
public installation requirements. Only s17, s19 and s21 passed.

The constructor started with three projections. It evaluated compositions
by their eight truth bits and retained one program per distinct behavior
until closure. It got 10, 10 and 7 behaviors respectively. It selected
s17 by size then identifier. It tested both polarities for a port forced
to agree with the output. On a one, port 2 (zero based) must be one.
Reversing ports and renaming operators selected s19, with the same
language and exact reply costs.

The learner received no universal-gate detector or target truth table
for joining partial solutions. It split requested examples, built
programs on the pieces, then tested the actual output constraints against
its library of expressions with one sensor as context. For modes 011,
101 and 110, even a constant zero exceeded every single legal cell and
wire. Its two-call program formed the conjunction of all three inputs.

I supplied the semantic closure algorithm, three-variable search space,
form of implication to look for, constraint splitting and conflict search.
I derived the bounds and the later rank extension. The solver found the
operator, programs, controlling port, conflicts, questions and deployed
circuits. No evidence here that it invented those general algorithms
or expanded its own search language without assistance.

## First invariant, an output needs a witness

Write x below y when every active sensor in x is active in y. All modes
are distinct nonempty proper sensor subsets. Reading costs one bit. The
supervisor can dispatch different local circuits after an answer.
The target is a vector of repair bits for each mode, rather than a
requirement to identify the whole mode.

Direct inspection of the learned table gives s17(a,b,c,d) = c AND
(b OR d). Follow port 2 through any circuit to a raw sensor. Whenever
the circuit is one, that sensor is one. The same implication holds with
the respective forced ports for the two other legal cells and therefore
even for mixtures. A compiler can never realize unrestricted OR.

On a surviving set of modes, an output can be built with s17 exactly
when it is monotone there and its positive rows all share a sensor.
Necessity follows from the preceding argument. For sufficiency, form
the conjunction of all active inputs in each positive example, then
combine the terms using their common sensor as the controlling input
at every join. Monotonicity excludes all negative examples. For zero
everywhere, conjoin every sensor. The proper-subset condition is essential.

This also explains why the actual recursive construction works. Two
partial positives sharing the same negative examples can be joined
with the common sensor. Two partial negatives sharing the same positives
can be combined by conjunction. The closure includes both expressions.
A single positive and negative can be separated by a projection because
the former cannot be below the latter.

## Exact cost for monotone requests

Choose a set S of sensors. Remove every mode activating at least one of
them. Each output's remaining positive examples must now share some
sensor, possibly a different one per output. The minimum size of such
an S is **exactly the worst-case number of replies**.

* Lower bound. Follow the all-zero path of any adaptive controller.
  Replace each question by its forced sensor. Every mode on which those
  sensors are zero must reach that leaf. The leaf circuits supply the
  remaining witnesses. Even an unreachable all-zero leaf is harmless.
* Construction. Ask the sensors in S. The first one supplies a shared
  active sensor for every output. On the all-zero branch use the
  residual witnesses. The same S works with simultaneous queries.
* Search. When a positive family lacks a common sensor, trim it to an
  inclusion-minimal conflict. Every solution must remove a member. Branch
  on sensors active in that conflict and retain the shortest certificate.
  A sensor can cover at most its active count, giving a lower bound with
  one additional sensor allowed for the final witness.

This is why 64 singleton modes with a request for a constant one need
63 replies. Every legal question can be one on at most one mode. The
fixed list ties the adaptive worst case, while early exit saves total
reads. All questions can be chosen before the first reply. Count **zero**
necessary adaptive dependencies on this family.

## Frozen checks

| Cases | Exact worst-case replies | Independent check |
|---|---|---|
| 415 three-sensor restrictions | 303 at zero, 104 at one, 8 at two | All adaptive trees over all legal cell behaviors |
| 3 panels with 8 sensors | 3 each | Exhaustive sensor subsets |
| 3 panels with 11 sensors | 3 each | Exhaustive sensor subsets |
| 3 panels with 14 sensors | 2 each | Exhaustive sensor subsets |
| 64 singleton modes | 63 | Singleton lower bound |

On the 415 cases, wires alone solved 180 without communication. One
s17 call per output or less solved 295. Allowing any one legal gate
also solved 295. Composition solved 303. The independent oracle allowed
arbitrary compositions mixing all legal operators and matched every
worst-case result. There is no strict advantage over that oracle.
A reversing label sequence 1,0,1,0 on sensor words 1,3,7,15 refutes
using only the common-sensor bound outside monotone targets. It needs
two bits even though a common sensor already exists.

The frozen solver considered 22,401 compositions, visited 960 search
states, checked 39,839 candidate joins and made 2,664 fusions. On all
2,152 possible rows in the 425 cases, early exit used 3,459 single-bit
replies against 6,060 for the full fixed lists. A borrowed byte was
restored after each lazy reply. The stored branches used 1,942 gates
in all, maximum 140 per branch. Running every row evaluated 49,746
gates, accounting for 136,220 local port inspections by path length.
The new packet is 1,865 bytes and cases occupy 85,855 bytes. Record
CPU seconds were 0.054 for learning, 0.005 for the packet, 0.071 for
construction, 0.149 for checks, 0.119 for the control and 0.002 for
sealing. Peak process RSS was 420,704 KiB on record and 43,328 on
replay. These are software costs. The theorem prices only replies.

## Second invariant, how many times must an output turn off?

This [post-run extension](clasp_order.py) addresses the failed reversal.
For comparable x below y count a drop if **any** required bit falls
from one to zero. Let h(x) be the largest number of drops along an
increasing chain starting at x. Let D be the maximum h. Moving upward
never increases h, and each drop decreases it strictly.

Suppose the surviving modes share a sensor that is on. Every monotone
question on this domain can now be built. A chain with D drops needs
at least D+1 contiguous leaves because all measurements are monotone
and a local repair cannot span a drop. If questions are fixed, each
changes at most once on the chain. Thus D questions are necessary.
All D thresholds on h suffice because equal-height modes have no
comparable drop. Adaptive binary search on the same thresholds needs
exactly **ceil(log2(D+1))** replies in the worst case by the leaf bound.

### Without an initially shared sensor

For a proposed budget d greater than zero, take each sensor in turn.
Its largest permissible yes region consists of the modes where it is
active and h(x) is strictly less than 2^(d−1). This is an upward-closed
set with a common sensor, so a circuit exists. Any valid first question
has a forced sensor and can only select a subset of this region. Its yes
set contains every higher mode of each selected point, so the point's
entire remaining drop chain must fit the yes subtree. Enlarging the
yes region to the stated maximum respects that bound, and shrinking
the no region preserves any feasible continuation. Recompute heights
on that residue. At zero budget check monotonicity and the individual
sensor witnesses. Empty probes are unnecessary, and a full probe
can always be skipped.

This reduces the choice of first question to at most one region per
sensor, regardless of the number of legal circuits. Residual search
can still be exponential. The algorithm assumes a known finite mode
table with exact readings and no bound on local circuit size.

### Reversal checks

All 4,096 paired targets on the complete six-mode three-input domain
and all 256 single targets on an eight-mode four-input domain matched
an independent adaptive decision oracle. Every generated branch ran
on its actual rows. On r variable sensors with one shared active and
one shared inactive sensor, require bit k to turn off when at least k
variable sensors are active. Here D = r. The r = 2 through 6 runs took
2, 2, 3, 3 and 3 replies in the worst case. For six, any fixed list
needs at least six. With projections alone even adaptive sensing needs
all six because changing an unqueried input changes a required output.
The three-reply controller used 7,252 local calls and 20,631 inspections
over 64 modes. A reduction in remote replies can cost substantial local
work. The shared sensors in this construction are fixed by the domain.
No constant instruction is available.

[Lean](Clasp.lean) checks propagation of the forced input, the
all-zero path lower bound and the shrinking argument for a maximal
region under its stated premises. The rank argument, compiler and
application to the recovered library are outside Lean. Three adaptive
replies demonstrate the value of conditional selection. They do not
demonstrate three successive inventions.

## Replay from this directory

    python3 -B -W error audit_clasp.py check
    python3 -B -W error clasp_check.py
    python3 -B -W error clasp_order.py
    python3 -B -W error clasp_proof.py
