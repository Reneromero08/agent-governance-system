# Catalytic Scientist IV · What one forecast error reveals and four measurements miss

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim

Research-Gate: diagnostic negative result for compass-counterfactual/088. STOP_LOCAL_TUNING.

**The Compass used its error as a measurement of hidden variation.** It
recovered an intermediate operation from CatOS, then fit a second rule
that predicted how the error would evolve on EigenBuddy. All 128
single and paired forecasts were correct. It declined all 64 triples.
The analytic comparator solved every case on these two panels at the
same observation budget. A short repeat detector tied the Compass.

The most consequential finding came from the separate mathematical
audit. Two physically distinct mixtures of rotation matrices can agree
at powers 1, 2, 4 and 8 and disagree at 16. Both the learned check and
the winning comparator can accept the same wrong answer. The counterexample
is outside the scored sample. The analyst constructed it after scoring.

[Protocol](OVERTONE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/088.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/088.result.json) · [Row evidence](overtone_records.json) · [Program bank](overtone.holo)

## What the learner did

[Gate 087](linkage.md) found the receiver had already seen a useful
operation inside its search. This trial asked whether a **part** of a
successful explanation could be a better transferable object than the
answer.

1. The [CatOS coefficient backend](../../riemann_holtz_2612/prime_phase_forms.py)
   supplied two streams of eight input and output pairs on distinct
   primes, with no prime, operator, gap length or intermediate response
   labels. One example was 0.28125 → 0.9103097915649413. The learner's
   first shortest fit was “subtract two, square, subtract two, square.”
2. The [program search](overtone.py) considered seven distinct
   contiguous fragments. The operation \(f(x)=(x-2)^2\) cost two
   primitive instructions. Its two encodings called it twice and three
   times, total description length 7. Sharing the entire first solution
   cost 8. The chosen fragment went through a 256-byte matched CAT_CHAT
   frame and was recovered intact after a second frame check.
3. In a different subsystem the receiver saw only three scalar readings
   for each of eight calibration pairs. On the first row it saw
   1.745551, 1.156486 and 0.994251. Applying the received operation to
   the first value forecasts only 0.064744. The signed error of about
   1.092 became an input to a second search. The sixteenth tested
   product, after fitting its coefficient, matched all eight examples.
4. The system stored both programs in CatOS V5 and used the cold-mounted
   bytes for inference. For each new case it read the first two values,
   forecast with and without the correction, then checked the time at
   which they disagreed most. It could decline to forecast power 16.

We supplied the two source views, the mean squared trace readout,
the fragment and product grammars, the choice to feed back residuals,
the discrepancy policy, thresholds and comparator knowledge. The learner
selected the fragment, multiplier, factors and individual check time.
It did not invent those search strategies or discover the task boundary.
The fitted second program uses the first by construction. The repeat
control below rules out a need for two-stream compression in this case.

## What the error means

For a real two by two matrix with determinant one, write
\(r_t=\operatorname{tr}(A^{2^t})^2\). The trace identity gives
\(r_{t+1}=f(r_t)\). The sensor averages these values over hidden
components. Let its reading be \(m_t\). For **any** finite mixture,

\[
e_t=m_{t+1}-f(m_t)=\mathbb E[(r_t-m_t)^2].
\]

The miss measures the variance exactly in real arithmetic. The
learner found the following dynamics for that quantity on equal pairs.

\[
m_{t+1}=f(m_t)+e_t,\qquad e_{t+1}=4f(m_t)e_t.
\]

Indeed, two values \(m\pm h\) become values centered on
\(f(m)+h^2\) with half-difference \(2(m-2)h\). Squaring this
difference from the mean gives the rule. A single value has zero
variance. For a general mixture with centered moments \(\mu_j\),

\[
e_{t+1}=4 f(m_t)e_t+4(m_t-2)\mu_3+\mu_4-e_t^2.
\]

The residual has a meaning across all mixtures. The law describing
its evolution has a narrower range. For equal triples,
\(\mu_4=3e_t^2/2\), so the missing term is
\(4(m_t-2)\mu_3+e_t^2/2\). It can vanish even for a genuine triple.

FormalGen and Lean 4.37.1 verified the [trace, center, contrast and
squared error identities](Overtone.lean) over commutative rings.
The variance interpretation, model selection and numerical tests
are separate arguments.

## One frozen trial

The held-out [software backend](overtone_lab.py) uses continuous
EigenBuddy V4 linear blocks. The driven panel multiplies two blocks
and applies a supplied determinant-one shear. Each panel has 32 singles,
32 pairs and 32 triples. A correct answer scores +1, an error −1 and
a refusal zero. Every issued answer by every arm was correct on this
sample. Consequently the entries below are both utility and hits.

| Procedure | Commuting | Driven |
|---|---:|---:|
| Compass with learned error | 64 | 64 |
| Share entire first program | 0 | 0 |
| Shuffle second stream by one | 0 | 0 |
| Remove error correction | 32 | 32 |
| Detect shortest repeat in the first program | 64 | 64 |
| Fix check at power 4 | 64 | 64 |
| Fix check at power 8 | 64 | 64 |
| Cold identity, quartic regression or always decline, each | 0 | 0 |
| Analytic pair model | 64 | 64 |
| Analytic pair model with triple recovery | 96 | 96 |

**Capability passed.** Each panel met both 30/32 floors with 32/32,
zero wrong answers and 32 jointly rescued pairs against whole,
shuffled and deleted feedback. The minimum signal was 8. Recovery
and frame checks found zero changed instructions. Power 4 was chosen
33 and 32 times respectively, power 8 the other 63 and 64.

**Competitive advantage failed.** Utility fell 32 short of the
strongest comparator in each panel. The required lead was 2. The
expert can use a failed early check to infer the third moment and
recover the triple by solving a cubic. It knows the form and maximum
cardinality of the mixture. Also, simply extracting the repeating word
from the first answer found exactly the same two learned rules, with
half the source data. Either fixed check tied the adaptive policy.
These observations do not support a claim of superior autonomous
research yield, indispensable communication or learned query design.

## An exact failure that both checks miss

This is a post-trial deduction for a larger class of rotation matrices.
It does not change any observation or test result. Take
\(h=\sqrt{32/35}\) and \(m=2+h/4\). Compare two equally weighted
lists of initial squared traces,

\[
P=(m+\sqrt 2 h,m-\sqrt 2 h),\qquad T=(m+h,m+h,m-2h).
\]

Both have mean \(m\) and variance \(2h^2\). Each entry \(r\) lies in
\([0,4]\), so rotation by \(\arccos(\sqrt r/2)\) realizes it.
The repeated reading in the triple is allowed. This proves existence
for rotations, without assuming a particular network seed yields them.

For the triple the skew moment is \(-2h^3\). The additional term
\(4(m-2)(-2h^3)+(2h^2)^2/2\) vanishes. After one step the triple has
the same shape with \(h'=-h^2/2\) and \(m'=33h^2/16\).
Demanding \(m'=2+h'/4\) makes the cancellation happen a second time.
Solving that condition gives \(h^2=32/35\). This is how the example
was constructed.

| Matrix power | Pair mean | Triple mean |
|---|---:|---:|
| 1 | \(2+h/4\) | \(2+h/4\) |
| 2 | \(66/35\) | \(66/35\) |
| 4 | \(528/1225\) | \(528/1225\) |
| 8 | \(3726852/1500625\) | \(3726852/1500625\) |
| 16 | 0.448821122456 | 0.434739997732 |

The difference is exactly \(31708938240/2251875390625\). Even **both**
checks leave the observations identical. Every deterministic controller
using just those readings must issue the same answer or abstain on both.
The accuracy intervals are disjoint. Randomization gives the same
conditional output distribution and cannot guarantee success either.
The actual learned policy selects power 8 and accepts the pair forecast
on the triple. The analytic comparator checks power 4, sees a match
and never invokes its triple branch.

The [additional Lean file](OvertoneCollision.lean) verifies agreement
from power 2 through power 8 and a gap above 0.01 at power 16 using
integer numerators with denominators squared at each step. The initial
rotation construction is a pencil-and-paper argument. The [audit](audit_overtone.py)
recomputes the rational values, checks their gap against scoring tolerance
and calls the sealed predictor on this example.

## Which measurement changes what can be known?

Power 3 gives \(g_3(r)=r(r-3)^2\) by the determinant-one trace identity.
Equal first and second moments cancel its lower terms, leaving the third
moment. On these two mixtures the mean power-3 gap is \(2h^3\), also
verified as a polynomial identity in Lean. This does not by itself
solve every case. A symmetric triple can have the same first three
moments as a pair.

**Four readings suffice in exact arithmetic** with equal weights and
at most three components if the powers are 1, 2, 3, 4. Each
\(g_k(r)=\operatorname{tr}(A^k)^2\) is a monic polynomial of degree
\(k\) in \(r\) for \(k\ge 1\), by the trace recurrence for \(A^2\)
with trace \(r-2\), followed by adding two to the trace of \(A^{2k}\).
These four readings recover the first four raw moments by triangular
elimination. Zero variance means a constant. Otherwise
\(\mu_4/\mu_2^2\) equals 1 for a pair and \(3/2\) for a triple.
For the latter, the centered components are the three roots of
\(z^3-3\mu_2 z/2-\mu_3=0\), counted with multiplicity. Their power sums
give the fourth-moment ratio above. This identifies the component
distribution and all subsequent returns.

**Why any single extra power from a fixed finite menu can fail.**
This lower bound concerns exact universal prediction after the first
two powers, with the target power 16 excluded. It assumes an unknown
mixture of up to three equal-weight components. The preceding table
gives a concrete finite-tolerance example for the original menu.

Fix an interior mean \(m\) and small positive standard deviation \(s\).
Compare a symmetric pair with a triple of the same mean and variance.
Write the centered triple as \(s\) times the roots of
\(z^3-3z/2-c=0\). Near \(c=0\) the roots are distinct and real,
with standardized moments \(0,1,c,3/2\) of orders one through four.
The pair has standardized moments \(0,1,0,1\). For a polynomial \(g\),
Taylor expansion of the triple mean minus the pair mean yields

\[
D_g=s^3\{a_g c+\tfrac12 s b_g+O(s^2)\},
\quad a_g=g'''(m)/6,\quad b_g=g''''(m)/24.
\]

For each allowed \(k\ge3\), choose \(m\) avoiding zeros of \(a_k\)
and of \(a_k b_{16}-a_{16}b_k\), with subscripts denoting \(g_k\).
This is possible simultaneously. The latter polynomial has nonzero
leading coefficient because the corresponding degree factors
\(k-3\) and \(16-3\) differ. The implicit function theorem applied to
\(D_{g_k}/s^3\) gives a real \(c=-s b_k/(2a_k)+O(s^2)\) making the
extra reading identical. Yet

\[
D_{g_{16}}=\tfrac12 s^4(b_{16}-a_{16}b_k/a_k)+O(s^5)\ne0
\]

for sufficiently small \(s\). Finiteness gives a common \(m,s\)
for the entire menu, so even an adaptive choice based on the first
two readings faces an indistinguishable alternative for its selected
power. Repeating either of the first two observations adds no information.
For a menu containing only repeats the concrete table already suffices.
The triple can depend on the chosen third power. This argument does
not apply to arbitrary new sensors or claim a fixed numerical gap
as \(s\) tends to zero. It is an analytic deduction, outside the
Lean certificates.

The research implication is to seek a rival explanation that agrees
with **every available observation** and changes the decision. A
check chosen to disagree with an already inferior predictor can be
irrelevant to that rival. In the collision, changing which powers are
observed works where adding another doubling fails. Any future test
must let the controller propose that change without supplying this
answer and compare against direct moment recovery on fresh problems.

## Cost, custody and replay

- The candidate tested 4,951 words and 16 products. Repeat detection
  required the first 1,110 words, a short period scan and 16 products.
  The shared run counted 10,253 word and product evaluations across the
  live and scrambled searches and feedback fits. The quartic fit, root
  solves, sensor generation, proof checks and both channel operations
  are included in process costs. The analytic comparator used no
  development data or channel.
- Candidate development used 16 source pairs and eight calibration
  rows of three readings. Each active procedure used three readings
  per scored case, 576 across both panels. The harness shared 768
  distinct pre-score readings across procedures plus 192 private
  scoring labels. The comparator has prior mathematical knowledge.
  Transfer used 256 bytes plus a separate 256-byte validation frame.
- The calibration and two panels generated 16, 192 and 384 block
  applications. All 592 reversible Q16 tape rows were restored after
  disturbance. Forecasts concern the continuous matrices before
  rounding. EigenBuddy weights stayed fixed. Hardware dependency none.
- The [original run](overtone_cost.json) used 7.4284 seconds wall,
  10.8619 CPU seconds, 447.508 MiB peak RSS by the larger of the
  process and child maxima, and a 2,688-byte V5 bank. Timings cover
  the shared trial, excluding the separate replay and analytic audit.
  They do not measure standalone arm speed.
- The [source ledger](overtone_ledger.json) binds the initial plan,
  sealed scripts and inputs. [Predictions](overtone_choices.json)
  were hashed before [scoring](overtone_gate.json). Read-only replay
  recovered the same decisions and result bytes. Independent
  eigenvalue sums agreed with the matrix powers to within
  \(3.5\times10^{-14}\) and population variance with the residual
  to within \(3.6\times10^{-15}\). These finite checks give no
  statistical guarantee for other initializations.

From this directory in the Lab checkout run

```bash
bash overtone.sh replay
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B audit_overtone.py
```

The preregistration commit was `51c991ec8`. The trial budget is spent.
Both panels are retired. The Catalytic Scientist moonshot remains active.
