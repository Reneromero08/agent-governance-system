# A learned phase reference transfers, and an invisible reversal breaks it

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_interference.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-calibrated interference and transfer across invisible transitions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim

Research-Gate: diagnostic exact identifiability and constructive counterexamples

**The persistent learner reconstructed 12 of 12 fresh mixtures in worlds
where the old sensor could never see a return. Erasing its calibration
left all 12 unresolved.** A second test broke every reconstruction while
preserving every available observation. The transferable assumption is
that the instrument keeps the same phase convention across worlds.

[Goal](GROWTH_TEST.md) · [Protocol](INTERFERENCE_TEST.md) e8909cdaf ·
[Learner](interference.py) and [grader](audit_interference.py) f986a496c ·
[Ledger](interference_stream.jsonl) · [Additional falsifiers](interference_limits.py)

```sh
python3 -B audit_interference.py check
python3 -B interference_limits.py check
```

## What the Compass did

[Echo](echo.md) mistook a seven-cycle for extinction. I changed the
available observations. The new device combines two prepared signals
and gives one real number. Its coefficients are hidden. I supplied
the quadratic feature family, all nine substitutions of zero, X and Y,
the real and complex targets, calibration equations, the rule for
rebuilding the basis, breadth-first extension and the positive residual
criterion. I also arranged the sequence of environments and stable
device names. No intermediate solutions, paths or dimensions entered
the learner. Its only persistent state was a dictionary of inferred
meter settings and executable linear combinations by instrument name.

The learner solved for weights on raw readings. It chose which action
prefixes supplied independent references. It rebuilt its model when an
observed phase fixed the remaining coefficient. On the return to the
seven-cycle it could now measure a complex mixture. On the first pass
it predicted every return correctly but withheld that mixture.

| Rig | First nonreal return word | Odd coefficient | Verified chain | Readings at discovery |
|---|---|---:|---:|---:|
| B | 101000 | 8 | 5 | 213 |
| C | 03213332203 | 2 | 10 | 664 |
| D | 01003301321120111 | -6 | 16 | 1,382 |

Every word returned i. For example, on D, exchanging the two input
ports cancels the common even part in their difference. The learned
complex program for x and y was

```text
(-D(0,0) + D(0,x) + D(0,y))/8
+ (-1/16 - i/12) D(x,y) + (-1/16 + i/12) D(y,x).
```

Here 0 means silence, distinct from the empty source preparation.
The same weights worked on four new dense worlds on D. The learner
had no access to the hidden state of the unknown mixture.

## Which dependencies held

There were 130 final additions. 126 passed the full ancestry test.
The grader projected each new vector onto the earlier physical span,
checked its residual and ruled out a nonzero overlap with every
shorter reference by separately extending the physical reachable span.
For each non-root parent used, it reran from the incoming memory
while refusing every installation on that complex line. It credited
a child only when the remaining references missed the residual and
all earlier dependencies passed. Four dense additions lost credit.
All 28 parent cuts on the signal paths also removed the calibration
witness. The 31 provisional additions before restarting received no
extra depth credit. The final calibration and transfer are separate
outcomes.

**The longest chain was 16 on the engineered path and two on every
fresh dense world.** Each link adds one direction under a fixed
algorithm. This establishes dependence inside the learner. It does
not establish 16 different methods of discovery or a lower bound for
all possible strategies. Echo's previous 15 used a different sensor.

### A simpler explanation for the long paths

The registered short-word and repeated-action scan found none of the
three signals. After scoring I noticed that exactly one continuation
survives at every path position. A one-port norm test can follow it.
The separate script verifies this constructive shortcut, without
changing the frozen census. Test all four continuations, read the
return on the survivor, repeat until it has imaginary part. Four stock
measurements and one final joint reading suffice for calibration.
This takes 5n+5 readings and 5n(n+1)+2n action applications including
rollback. It got the identical words and coefficients in 35, 60 and
90 readings and 222, 682 and 1,564 applications. This comparison ends
at calibration. The shortcut gives no general closure certificate.

Conversely, consider a unit signal going into an absorbing sink versus
one circulating on a directed n-cycle. Every individual word has unit
norm on both. Every nonempty return before n is zero on both. For
any finite stopping horizon on the sink, choose n larger. Individual
lengths cannot certify closure in general. Pairing two references can
distinguish repeated from independent directions even at unit length.

## What is invariant

Write the joint response as

```text
D(x,y) = c + a ||x||² + b ||y||² + r Re<x,y> + t Im<x,y>.
```

Source and zero determine c,a,b,r. The real program cancels t.
For a return h = <source,p> with nonzero imaginary part, one joint
reading and the squared length of p determine t. The programs are
checked on five independent feature rows, sufficient for this family.
For a positive metric, the squared projection residual is invariant
under a change of orthonormal coordinates. Zero means the proposed
state is already represented. Exact images for each action on each
basis vector and the correct source and output give every future
word by linearity and induction. That is why a finite certificate is
possible here without a size bound. The result needs finite dimension,
exact arithmetic, accessible repeated preparations and a usable metric.

**Conjugation is the remaining ambiguity.** In a world whose ordinary
returns are all real, conjugate every action, both mixer weights and
the unknown mixture together. The source stays fixed, t reverses,
all returns stay the same and the joint signal becomes the conjugate
of the original signal before its length is measured. Hence every
adaptive sequence receives identical observations. Unique complex
coordinates must themselves conjugate. A real target survives this
change. An oriented answer can change even with perfect predictions.

In the post-census mirror check the stable instrument promise was
deliberately broken at entry to each dense world. The unknown input
was conjugated too, an admissible unknown outside the fixed +i generator
recipe. All 12 observation digests and programs matched. All 12 answers
failed in the hidden space and conjugating the coefficients repaired
all 12. This is an impossibility example under the expanded contract,
not an observed rate of drift. No amount of requerying those same
observables can certify orientation. A fresh asymmetric witness or
an answer valid under both conventions is needed. Compare the distinct
polarity problem on [Neon's board card](../../../../_refactor/handoffs/NEON-20261221014900.md).

## Complete frozen accounting

| Arm | Correct closures | Mixtures recovered | Source | Paired | Action applications | Templates |
|---|---:|---:|---:|---:|---:|---:|
| Persistent | 26 | 18 | 650 | 7,964 | 125,652 | 63 |
| Erase between episodes | 26 | 3 | 866 | 14,163 | 202,552 | 261 |
| Disable orientation | 26 | 0 | 1,002 | 19,924 | 604,816 | 36 |
| Suppress cross terms | 0 | 0 | 26 | 16 | 0 | 36 |
| Supply coefficients | 26 | 26 | 650 | 8,034 | 126,000 | 72 |
| Echo outside its promise | 16 | unavailable | 546 | 0 | 1,872 | 0 |
| Scan for phase only | unavailable | unavailable | 13,650 | 0 | 1,718,496 | 0 |
| 79 parental deletions | 0 | 0 | 1,351 | 13,700 | 220,608 | 45 |

Echo issued 10 incorrect certificates on seven ring episodes and
three signal paths. Its checker exhausts the reachable joint span of
model and world. The muted learner refused all 26. Every deletion
remained open. The other new arms withheld every unrecovered mixture.
The eight live refusals preceded orientation on their rigs. No cap
was hit. The live arm made four initial calibrations, solved for three
orientations and used 133 elimination steps and 25,005 weighted raw
terms. Counts include 260 paired probe readings costing 1,476 action
applications. On the 12 fresh dense worlds alone the live and supplied
arms both cost 276 source and 3,148 paired readings and 26,480 action
applications. Erasure cost 492, 9,372 and 103,632 respectively.
The oracle answered more tasks overall. There is no speedup claim.

Each preparation is recomputed forward and checked backwards to
restore its source tape. Applications count both directions. Each raw
pair query is billed separately from letters. The unknown samples
are supplied inputs. Hidden generation, exact arithmetic, caching and
grading are software costs. The complete recording took 17.91 s wall
and 17.88 s CPU, replay 17.36 s and 17.35 s, each at 420,704 KiB peak
process RSS. The first recording attempt failed before writing any
row because copying the symbolic numbers failed. I replaced that copy
with per-rig dictionary snapshots and resealed the source before
recording. The check regenerated all 26 rows byte for byte.

The next question is which decisions can be made with both orientations
alive. Let consequences determine the need for a new reference.
