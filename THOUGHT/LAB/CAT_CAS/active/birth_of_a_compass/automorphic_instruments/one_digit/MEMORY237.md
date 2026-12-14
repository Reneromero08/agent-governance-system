# How much can a prime observer forget?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch

**Two synthetic reports per fixed probe preserve the full history of
feasibility tests. Two actual reports can lose a later contradiction.**
The distinction matters when each report contains an unordered list.

The [geometry and binding study](GEOMETRY237.md) explains why the
reader must still intersect the constraints on the same latent state.
This study asks how to retain them with a fixed storage budget.

### A memory rule that does not need row identities

A state is a catalogue of $n$ products. For row $i$ let $x_i,y_i$
be the two split-prime differences from [236](SUPPORT236.md).
Each belongs to $[-4,4]$. Probe $j$ measures $u_i=y_i+c_j x_i$,
up to a known common absolute tolerance $E_j$. Every visit measures
all rows. The reporting order is uninformative and may change
arbitrarily. Unknown gains have already been canceled inside each
angular pair. We ask which states **could** explain every report.

Sort a new list $r$ and the true values $u$. A feasible matching
exists precisely when $|r_{(k)}-u_{(k)}|\le E_j$ at every rank.
Indeed, two matched edges that cross in sorted order can exchange
partners without exceeding the larger of their errors. Repeatedly
uncross to reach the sorted matching. Ties need no special convention.

For each probe and rank remember only $a_k$, the **lowest** reported
value at that rank, and $b_k$, the **highest**. Then every visit
together is equivalent to

$$ b_k-E_j\le u_{(k)}\le a_k+E_j . $$

Both $a$ and $b$ are sorted lists. They can be assembled from
different visits. Each new report just updates the two extrema at
every rank. Any other fixed constraints, such as Alice's observations,
can still be imposed. The equation holds pointwise on every candidate
state. It therefore preserves every later intersection, including
the result of probing a different prime. A rank may refer to a
different product at each projection. Matching across projections
still has to be solved jointly.

The first projection already shows the subtlety of memory. For three
separated ranks, move just one rank up or down on each visit. With
six different unique extremizers, all six visits are necessary if
you must preserve the endpoints by retaining *original* reports.
Six always suffice, one per endpoint. The same information fits in
two sorted lists of three numbers by assembling the extrema.

The result assumes fixed values, complete lists, the same tolerance
for every row of a probe, and arbitrary relabelling on each visit.
Likelihoods, counts of repeated observations, histories of instrument
changes and carried row IDs can change what the observer needs to
store. A calibrated probability forecast is a different objective.

### When a single future question characterizes the entire memory

Take a common set of possible states and histories made of constraints
from a fixed menu. Suppose that for any rejected state and any failed
constraint, some permitted future answer is possible at that state
and impossible for every state satisfying the constraint.

Under that condition, two histories have identical sets of feasible
states **if and only if** they allow the same single next answers.
If a state survives one history but fails a constraint in the other,
the assumed answer distinguishes them. The converse follows by
intersection. One-step equivalence therefore preserves *all*
continuations. [The Lean proof](Future.lean) checks the more general
one-sided inclusion implication and its extension to arbitrary suffix
predicates.

For real-valued sorted measurements with attainable independent
errors in the whole closed box, this condition follows from the
endpoints. If a state has rank $u_k>r_k+E$, report the whole sorted
vector $u+E$. Any state fitting that new report must have its rank
at least $u_k$, above the prior upper bound. Use $u-E$ on the other
side. This is an existence argument for a distinguishing answer.
The experimenter cannot command noise to take an endpoint.
A quantized or persistent-error instrument need not allow the
same continuation. The finite counting arguments below explicitly
use attainable integer endpoints on the abstract scalar alphabet.

### A finite cost in bits

Use trillionths as integer ticks and take the two actual filters
with indices 1 and 7 from [the measurement menu](bound236.json).
Their slopes are $-0.864501850484$ and $27.463985491171$ and the
caps are 116315810514 and 207527058732 ticks. The catalogue is held
fixed. The memory cost below is a fixed-length message after at least
two visits to each probe. It excludes the shared decoder, the base
coordinate observations, local work space and the choice of probe.
The observer must preserve compatibility of future reports, including
counterfactual reports, even when no direction decision is requested.

**499 bits suffice.** Write $T=10^{12}$, $C_j=T c_j$,
$M_j=4(T+|C_j|)+E_j$. For a valid history all reported values lie
in $[-M_j,M_j]$. Per projection the sorted vector $a$ costs a
subset rank among $\binom{2M_j+n}{n}$ choices. Add each zero-based
index to the shifted entry to make the subset strictly increasing.
Each $b_k-a_k$ lies between zero and $2E_j$. The [streaming
encoder](rank237.py) therefore uses a mixed-radix code with capacity

$$ 1+\prod_j \binom{2M_j+n}{n}(2E_j+1)^n . $$

The spare symbol handles an impossible width or an out-of-range
reading. Other contradictions can stay encoded until the joint
test. The resulting integer fits in 499 bits, or 63 bytes with
padding. This is an information bound on the message, not the
allocated size of a Python integer. The implementation encodes
and decodes after each visit. The first partial visit and knowledge
of which probes have been used are outside the fixed schedule.

**490 bits are necessary in the free scalar model.** Use the
independent projection rectangle $|u_1|\le 2T$, $|u_7|\le 66T$ in
ticks. Solving the two linear equations row by row gives
$|x|,|y|\le4$ in physical units everywhere in that rectangle. In
particular the inverse bounds are
$(2+66)/(c_7-c_1)<4$ and
$(2c_7-66c_1)/(c_7-c_1)<4$. Pair the sorted ranks in the two
coordinates in any fixed way.

For each probe write $L$ for that rectangle radius. Choose $n$
sorted minima in $[-L+E,L-E]$, with adjacent gaps at least $2E$.
Subtract $2E$ times the index to count them. Choose widths in
$[0,2E]$ independently. The maxima remain sorted. The two lists
themselves realize this history and both extreme true vectors
$a+E$ and $b-E$ lie in the rectangle. The greatest possible next
report at each rank is $a+2E$ and the least is $b-2E$. These entire
vectors are attainable. Thus different endpoint records have
distinguishable future answers. The number is at least

$$ \prod_j \binom{2L_j-2nE_j+n}{n}(2E_j+1)^n . $$

Its ceiling log base two is 490. The remaining nine bits are an open
gap. There is no such lower bound here on sign decisions alone or on
the more restricted set of reports a physical Euler product produces.

### A window with an exact answer

Restrict **past** reports on each probe to $[-E,E]$. Future questions
still have the full alphabet. Every pair of sorted lists $a\le b$
can be stored as the two reports themselves. The same separation
argument works since $2E\le L$. After shifting by $E$ the tables are
boxed plane partitions with two rows, $n$ columns and height $D=2E$,
up to reversing order. The [MacMahon product formula](https://www.mat.univie.ac.at/~kratt/akkomb/stanplan.pdf#page=4)
gives

$$ B(D,n)=\binom{D+n}{n}\binom{D+n+1}{n}/(n+1). $$

For the two filters, $\lceil\log_2(B(2E_1,3)B(2E_7,3))\rceil$
is **444 bits exactly**. This describes a restricted class of
histories. We did not assume the measured catalogues occupy this window.

The [rank and inverse](count237.py) skip empty stretches by binary
search. After adding column indices to make two subsets, every
prefix of the first subset must have at least as many entries as the
second. With $m$ sites left and $a\le b$ entries outstanding, reverse
the suffix and swap rows. The number of legal completions is
$\binom mb\binom ma-\binom m{b+1}\binom m{a-1}$. Reflect the prefix
through the first forbidden lead to count the invalid paths in the
subtraction. Simultaneous entries are allowed. [Small exhaustive
checks](count237.json) enumerate all past pairs on grids through four
rows and radius three. Large-code tests exercise both ends and
interior ranks without enumerating the collection.

### What happened on the actual reports

[Registration](MEMORY_PLAN237.md) 3f1f97282, [blind calls](read237.json)
and tag readings sealed at 03c36170d. Each mixed probe returned a new
permutation and bounded error on each visit. Hash-selected opposite
log shifts of up to 9.49 ppm were applied to the nominal readings.
The earlier character model and 10 ppm error envelope apply.
For the mixed observations only, 32 visits to each of two probes on
three products make 192 scalar reports. The full history and the
compressed record were scored against the same paired reference and
the same two unordered base columns.

| Correct directions | One visit each | Eight each | Two actual visits chosen retrospectively | 32 each, compressed |
|---|---:|---:|---:|---:|
| Fresh balanced, 96 | 85 | 86 | 86 | 86 |
| Fresh faint, 96 | 53 | 58 | 55 | 59 |
| Picard masks, 220 | 220 | 220 | 220 | 220 |

The control selected two visits per probe maximizing the number of
rank endpoints retained, breaking ties by earliest indices. It does
not optimize direction answers. All protocols retained the true
witness, with other cases withheld. The two-visit control changed
seven lists of possible discrete explanations on the faint group,
including four orientation refusals that the full record resolved.

Of 384 fresh projection streams, **none** retained all six endpoints
with two original visits. The exact minimum was three visits in two
streams, four in 11, five in 113 and six in 258. This is a statement
about preserving the recorded extrema. Other model constraints can
make an extreme irrelevant for a particular decision. The six Picard
levels contribute 220 overlapping groups, separate from the fresh
characters. See the [grade](grade237.json) and [independent checks](test_237.py).
The second solver reconstructed every final discrete witness mask
from the original lists in both frames by intersecting polygon edges.

### Reproduction

Use managed disk-backed Scratch via TMPDIR, Python with python-flint,
NumPy, SciPy and Matplotlib, and the Lab Lean 4.35.0 pin. The inputs
and seeds are public. The separation between measurements, forecasts
and grading is procedural.

~~~bash
set -e
for step in freeze stream read tag grade rate helly count wave verify figure
do
    bash ../compass_cpu.sh "${step}237.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_237 test_236 test_235 test_234 test_233
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

[FormalGen](verify237.json) checks 11 Lean lemmas and 44 arithmetic
comparisons. The proofs cover conditional continuation, scalar
interval operations, uncrossing two edges, indistinguishability,
tag consistency and the explicit three-strip contradiction and
pair witnesses. Full sorting, the counting arguments, the model,
the numerical enclosures, enumeration and file provenance remain
separate. The strict directory audit concerns the existing
mechanism chain.

carrier: catalytic_tape
geometry: a three-product catalogue as two independently sorted projection lists with bounded errors
tape-native loop: shuffle each visit, encode rank extrema, decode possible reports and verify against the underlying products
repro: bash ../compass_cpu.sh verify237.py --check
hardware dependency: none
