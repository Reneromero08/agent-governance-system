# Can a conversation beat the one-way price?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch

**Feedback cannot reduce the worst-case total below five bits on
the promised 48-product problem. Shared randomness can reduce the
expected length without risking a wrong answer. If refusal is allowed,
a shorter fixed message can work surprisingly often.**

![Exact rank-sampling coverage and the fixed-budget minimum](FEEDBACK235.png)

This extends the [previous one-way result](MESSAGE234.md). The same
[registration](JOINT_PLAN235.md) also asks how much can change when
we keep the row association between [two different primes](JOINT235.md).

### What is counted

Alice and Bob see independently ordered versions of the same $N$
Gaussian products, with one unknown reflection of Bob's angular index.
Each local oracle gives magnitudes with up to 10 ppm individual
relative error, at real exponent six. Repeated or adaptive probes are
allowed. Noise can be persistent. There are no labels, common gains or
other side channels. Both know $N$, the model and the meaning of their
coordinates. The output is Bob's local decision.

For the list $x$ of true $2+i$ minus $2-i$ differences define

$$J_i = (x_{(i)} + x_{(N+1-i)})/2,\qquad
K=\lceil N/2\rceil,\qquad \rho=\max_{1\le i\le K}|J_i|.$$

We have local rank midpoint estimates $a_i,b_i$ with errors at most
$E_A,E_B$ in their own conventions. Write $T=E_A+E_B$. Reflection
negates all the midpoints. At the high setting $E_A=.01555$,
$E_B=.01415$, $T=.02970$. The earlier .057797 figure belongs to the
different archived 48-product setup.

With exact scalar values and $\rho>0$, the first nonzero midpoint
has the same rank on both sides. Its sign costs one bit, independent
of $N$. The trouble is that a small perturbation can change the rank
or the sign. On the 24 fresh lists this ungated shortcut got list 10
wrong even on the nominal reports, which already have filter error.
The [explicit interval example](edge235.json) flips the first
midpoint by two trillionths without changing a much larger one.

### The theorem for interactive conversations

Suppose $2T+E_B<h\le4/N$. For the free Gaussian product class on
$\rho\ge h$, the minimum number of possible terminal transcripts of
a deterministic protocol is **exactly $K+1$**, even allowing feedback.
With a binary conversation tree this gives minimum maximum depth
$\lceil\log_2(K+1)\rceil$. Count both directions. The next speaker
and termination are prescribed by the conversation so far. Any other
informative action, timing or silence must itself be charged. Local
queries are not communication.

The upper bound is the earlier [rank message](MESSAGE234.md). If
some $a_i>T$, Alice sends the index of a largest $a_i$. Bob uses
the sign of $b_i$. Otherwise Alice sends zero. Bob negates the sign
of a largest absolute midpoint if its magnitude exceeds $2T$ and
withholds otherwise. The true sign $s$ satisfies $|a_i-s b_i|\le T$.
In the zero case $s b_i\le2T$ for all $i$, so any sufficiently large
entry points in the negative direction in Alice's convention.
The promise rules out refusal.

**Lower bound.** For $v$ on the boundary of $[-h,h]^K$, choose
the ordered differences

$$x_j(v)=4(2j-1-N)/N+v_{\min(j,N+1-j)}.$$

These are sorted, in $[-4,4]$, and give $J=v$. Put weights
$x_j/2,-x_j/2$ at the split pair and zero elsewhere, with unit gain.
Use the exact magnitude oracles at these points. Negating $v$ is
reflection followed by reversal of the private order. This is the
[free product construction](MESSAGE234.md).

For a fixed deterministic protocol let $A(v),B(v)$ be the private
inputs in the direct frame. Give each boundary grid point $v$ the
color of the **entire** conversation on $(A(v),B(v))$. Subdivide
each edge into $\lceil 2h/.001\rceil$ equal steps. Every boundary point
lies within .0005 of a grid point in maximum norm.

With at most $K$ colors, take for each color the finite union of
closed .0005 balls around its grid points, restricted to the boundary.
The resulting closed sets cover a copy of $S^{K-1}$ by odd radial
projection. The [Lusternik–Schnirelmann antipodal cover theorem,
Theorem 5.4, p. 17](https://kam.mff.cuni.cz/Matematika%2B%2B/topo.pdf#page=17)
gives same-colored points $u,w$ with $\|u+w\|_\infty\le.001$.
For $K=1$ take the two endpoints. It is the **thickened grid sets**
that are closed. The speakers' rules can be discontinuous. There
is no assumption of a smooth equator of blind points.

Cross the two conversations. The pair $(A(u),B(w))$ follows the
same transcript. At each step Alice sees the prefix and private
input she had at $u$, and Bob sees those he had at $w$. This induction
works for any number of turns and permits arbitrary local adaptive
computation. Bob therefore returns the direct answer he had at $w$.

But this crossed pair is admissible in the **reversed** frame at $u$.
After row reversal the true differences seen by Bob differ from those
at $w$ by at most .001. Each of the two split weights moves by at most
.0005. For $r=1/125$ the log-magnitude derivative of each factor in
its weight is bounded by $r/(1-r)^2$, directly from the quadratic
factorization in [the previous proof](MESSAGE234.md). Consequently

$$L=.001\,r/(1-r)^2,\qquad
|Y-Z|/Z\le e^L-1\le L/(1-L)<8.130\ {\rm ppm}.$$

Here we use the **exact report at $w$**, with no new midpoint report
for Bob. The finer grid pays for this. It works simultaneously for
every possible Bob query. Alice's direct reports are exact. Bob
would have to return reversed, a contradiction.

Only finitely many direct and crossed oracle pairs were used. If a
randomized protocol were correct and finished within the budget
with probability one on each input, the intersection of these finitely
many probability-one events would still have probability one. Fix
both random tapes there and apply the deterministic proof. This
covers private and public coins under a hard budget. The proof also
works for arbitrarily small **positive** adversarial noise by taking
a finer finite grid whenever the same upper-bound premise holds.

The [finite witness](edge235.py) at $N=4$ walks half the boundary of
a square of radius .4 in 1,600 steps, negating alternate points.
Neighboring vertices conflict and the endpoints are exact antipodes.
Two colors cannot cover this 1,601-cycle. The [Lean verification](Conversation.lean)
proves the transcript-crossing induction, conditional separation and
lower bound, plus the Boolean cycle contradiction. It does not
formalize the topology, analytic oracle bound or probability argument.

### What the other budgets buy

* **Free feedback.** Bob can request a largest absolute midpoint.
  If it exceeds $T$ in magnitude he trusts Alice's returned sign.
  With the promise this always works. The request can have 24 values,
  followed by two possible replies. One forward bit is enough if the
  reverse channel is free. Charging both gives up to six bits here.
* **Variable length, no refusal.** With 25 symbols, use seven four-bit
  words and split each remaining four-bit prefix into two five-bit
  words. Add a shared uniform random shift modulo 25 to the symbol,
  independent of the fixed input, and undo it at the receiver.
  The mean is $(7\cdot4+18\cdot5)/25=4.72$ bits for **each** input.
  The maximum is five. This [post-registration construction](audit235.json)
  checks all 625 encodings. It is an achievable mean, with no optimality
  claim for mean length.
* **Refusal allowed.** Choose $d$ distinct ranks uniformly by public
  randomness independent of the observed lists. Run the original
  positive-or-zero rule on those ranks only. The $d+1$ symbols fit
  in $\lceil\log_2(d+1)\rceil$ bits. Let $H$ be the number of ranks
  where $a_i>T$ or $|b_i|>2T$. The code answers exactly when the
  random subset hits one of them. Thus the conditional coverage is

$$1-\binom{K-H}{d}\big/\binom{K}{d} \ \ge\ d/K\quad (H\ge1).$$

Under the promise, $H\ge1$. Equality is possible. Choose the center
construction with exactly one nonzero coordinate of size $h$. Inactive
coordinates cannot clear either gate under the local error caps.
The [sparse check](edge235.json) tests both signs at all 24 positions.
The bound is sharp for this rule. It is not a minimax lower bound
over randomized protocols. A fair guess on refusal converts the
guarantee to correctness at least $(1+d/K)/2$ if errors are permitted.

### New data, scores counted once

Registration 86ebbe662 and prediction seal b86dfde19. All 24 new lists
of 48 met the .08 promise. The full and two-way readers both gave
24/24 in both frames. The number of active ranks ranged from 18 to
24. The values below are exact coverage over all public subsets,
averaged over the lists. They are not counts of independent trials.
The [pressure trial](grade235.json) gave the same counts.

| Maximum bits | Ranks | Fresh lists pooled | Sparse input |
|---:|---:|---:|---:|
| 1 | 1 | 525 / 576 | 1 / 24 |
| 2 | 3 | 48,518 / 48,576 | 3 / 24 |
| 3 | 7 | 8,306,496 / 8,306,496 | 7 / 24 |
| 4 | 15 | 31,380,096 / 31,380,096 | 15 / 24 |
| 5 | 24 | 24 / 24 | 1 |

The three-bit result is a counting consequence of at most six
uninformative ranks on these lists. It says nothing about the
likelihood of a sparse input in a physical spectral ensemble.

### A restricted Picard catalogue

A public table of well-separated magnitudes can replace the topological
problem by a finite lookup. Use the [same six numerical spectral
levels and branch lifts](PICARD230.md), based on [Aurich, Steiner
and Then's spectral data](https://arxiv.org/pdf/gr-qc/0404020#page=18).
The [previous even-sector intervals](correlate233.json) gave the
registered magnitude cuts 1.94, 2.15, 2.45, 2.594 and 2.675.
The smallest clearance exceeds .022006, larger than both readers'
errors (.01555 and .01415). Opposite lifts fall in the same bin
with opposite signs. All estimates are also well clear of zero.

Each reader independently adds the signs inside each bin and takes
the sign of the first nonzero sum. The first occupied imbalance
has the same location in the two frames. Alice sends one sign bit
and may pad a full tie arbitrarily because Bob detects it locally.
All 4,032 nonclosed subsets aligned and all 63 nonempty closed sets
refused, on nominal and stressed inputs. There are $2^{12}-1$ nonempty
subsets, with $2^6-1$ ways to take only complete pairs. There is no
external orientation. Without a message, a singleton and its
reflected counterpart in the opposite
frame give Bob identical possible observations and require opposite
decisions. Thus one bit suffices and is necessary in this restricted
problem, conditional on the spectral inputs and intervals.

These are recombinations of six reconstructed levels. The public bin
dictionary is extra information. This comparison does not establish
a scaling law for non-base-change Bianchi cusp forms. The wave input
is a reconstructed branch as in the [near-singularity model, §5](https://arxiv.org/pdf/2507.08788#page=21).
There is no measured black-hole signal. For the pinned artifacts,
checks and limitations see the [joint experiment](JOINT235.md).

carrier: catalytic_tape
geometry: a finite antipodal grid of private measurement oracles and transcript rectangles
tape-native loop: cross private inputs, count messages, restore both views and test the signed decision
repro: bash ../compass_cpu.sh verify235.py --check
hardware dependency: none
