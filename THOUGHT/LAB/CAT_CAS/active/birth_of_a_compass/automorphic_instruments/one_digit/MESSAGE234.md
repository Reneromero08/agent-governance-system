# How much does one orientation bit cost?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify234.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes

### What costs more than the answer?

The answer is one sign. The reader may also have to communicate
**where to look for a sign**. A catalogue can carry that information
even when no product can be singled out. For example, take several
copies with identical nonzero prime difference and a large enough
margin. No row is unique. Counted with multiplicity, they agree on
which way the difference points.

![Communication and coverage](MESSAGE234.png)

This is a worst-case result for the [registered problem](UNLABELED_PLAN234.md).
See the [experiment](UNLABELED234.md) for what actually happened on
the lattice products and numerical Picard data.

### The one-way problem

Each of two readers observes an independent permutation of the same
multiset of $N\ge1$ [Gaussian products](PAIRS233.md). In each row,

$$Y_m(t)=G\prod_p |1-x_p z_p+z_p^2|^{-1},\qquad
z_p=e^{-4im\arg p}|p|^{-6-it}.$$

The primes are taken up to units. Weights are free in $[-2,2]$.
The reader chooses integer $m$ and real $t$, with $n=4m$. The gain
is arbitrary and positive, common within a pair. Any positive report
$Z$ with $|Y-Z|\le10^{-5}Z$ is allowed, including systematic errors.
Bob's index may be reversed at every site. Simultaneous conjugation
of the weights and reversal of the index leaves every reading unchanged.

Use Alice's convention. Write $x_j$ for the difference between the
two weights at $2+i$ and $2-i$ in row $j$. Thus $x_j\in[-4,4]$.
Bob sees differences with one unknown common sign $s$ relative to
Alice. Local estimates have absolute errors at most $E_A,E_B$. Write

$$T=E_A+E_B,\quad K=\lceil N/2\rceil,\quad
J_i(x)=\frac{x_{(i)}+x_{(N+1-i)}}{2},\quad
\rho=\max_{1\le i\le K}|J_i(x)|.$$

Parentheses denote increasing signed ranks. The distance in maximum
norm between the sorted list and its sorted reflection is $2\rho$.
Here $\rho=0$ means equality of the two scalar multisets. Reflection
of the entire product catalogue is a stronger condition.

**Theorem.** Suppose local estimates as above are possible and

$$2T+E_B < h \le 4/N.$$

On the promise $\rho\ge h$, the smallest alphabet for one deterministic
message from Alice enabling Bob to return $s$ every time has exactly
$K+1$ symbols. The upper protocol stays sound outside the promise by
allowing refusal. The lower bound allows both readers arbitrary local
angular measurements at the stated radial exponent, exact knowledge
of the model, and adaptive local choices. There are no shared labels,
arrival times, correlated gains, feedback or other side channels.
Variable timing or silence that conveys information counts as a symbol.

| Setting | $T$ | $2T+E_B$ | $h$ | Proven equality through |
|---|---:|---:|---:|---:|
| Low | .04942 | .12194 | .125 | 32 products |
| High | .02970 | .07355 | .080 | 50 products |

[Filter bounds](bound234.json) give these two instances. At 48 in
the high setting there are 25 possible messages, costing five bits in
a fixed-width encoding. A known favourable catalogue can take one bit.
The theorem is silent on the optimal alphabet beyond the table for
these promises, on two-way protocols and on smaller automorphic families.

### Upper bound from signed ranks

Sorting cannot increase the maximum error in a matched list. For
example, the rows up through true rank $i$ give at least $i$ observations
no larger than $x_{(i)}+E$. Counting from the other end gives the lower
bound. The result handles ties. Reflection reverses rank order, so
$J_i(-x)=-J_i(x)$ exactly.

Let $a,b$ be the two vectors of estimated midpoints in their own frames.
Then $|a_i-J_i(x)|\le E_A$, $|s b_i-J_i(x)|\le E_B$, hence
$|a_i-s b_i|\le T$.

1. If $\max a_i>T$, Alice sends an index of its maximum. Bob returns
   the sign of $b_i$ because $s b_i>0$.
2. Otherwise she sends zero. Now $s b_i\le 2T$ for every $i$. Bob
   chooses a largest absolute entry. If its magnitude exceeds $2T$,
   its sign in Alice's convention has to be negative. He returns the
   opposite of its local sign. In all other cases he withholds.

The reserved zero is a message. Refusal is Bob's local decision.
If $\rho>2T+E_B$, some $|b_i|$ exceeds $2T$ and refusal is impossible.
This proof does not need to reconstruct a single correspondence of rows.

### Why fewer symbols fail, even with more local probes

Consider the boundary of the $K$-cube $[-h,h]^K$. For each point $v$
on it and $1\le j\le N$ put

$$c_j=\frac{4(2j-1-N)}{N},\qquad
x_j=c_j+v_{\min(j,N+1-j)}.$$

The centers are $8/N$ apart. Since $h\le4/N$ the list stays sorted,
including at ties, and lies in $[-4,4]$. Opposite centers sum to
zero, so $J_i=v_i$ and $\rho=h$. Use weights $x_j/2,-x_j/2$ at the
split pair in row $j$, zero elsewhere, and gain one. These are
admissible free products. Reflecting every product and reversing
the private row order takes $v$ to $-v$.

It even suffices to consider finitely many catalogues. Put a rectangular
grid on the boundary by dividing each edge into
$\lceil h/.001\rceil$ equal steps. Every point of the boundary lies
within .001 in maximum norm of a boundary grid point. Color each grid
point by Alice's message on exact reports in the displayed row order.
This fixes the input to any deterministic adaptive encoder.

Suppose there are at most $K$ colors. For each color take the union of
the **closed** .001 balls about its grid points, restricted to the
boundary. These finite unions cover it. Odd radial projection identifies
the boundary with $S^{K-1}$ and preserves antipodes. By the
[Lusternik–Schnirelmann antipodal cover theorem, Theorem 5.4, p. 17](https://kam.mff.cuni.cz/Matematika%2B%2B/topo.pdf#page=17),
some color contains both antipodes in its closed region. For $K=1$
this is immediate. Hence two grid points $u,w$ with the same message
satisfy $\|u+w\|_\infty\le.002$. Continuity of the message rule was
never assumed.

Give Bob the first catalogue in the direct frame or the second in the
reversed frame and opposite row order. Corresponding differences are
within .002. For every probe, put $r=|2+i|^{-6}=1/125$. The quadratic
in the Euler factor splits into two terms with unit phase coefficients,
so its modulus is at least $(1-r)^2$. The derivative in absolute value
of the log magnitude with respect to the individual weight is at most
$r/(1-r)^2$. Each of the two changing weights has derivative of
magnitude $1/2$ with respect to its row difference. Thus a common
report, the geometric mean of the two true readings, is within log error

$$L=.001\,r/(1-r)^2,\qquad e^L-1\le L/(1-L)<8.130\ {\rm ppm}.$$

This gives one common answer for **every** possible Bob probe. In the
two worlds Bob gets the same message and observations but needs opposite
answers. This contradicts the guarantee. Positive adversarial error
matters here. With exact observations alone the thickening step could fail.

### An explicit four-product obstruction

[The finite witness](edge234.py) uses just $N=4$, $h=.4$, centers
$(-3,-1,1,3)$. Walk the top and left edges from $(.4,.4)$ to
$(-.4,-.4)$ in 800 steps of .002. Negate every second point. Adjacent
points now satisfy the same near-antipode inequality and the first and
last are exact opposites. A correct encoder needs different messages
on every neighboring pair. Two messages alternate for 800 edges and
give the same message at both ends. The closing edge rules that out.
The [801-vertex check](edge234.json) gives a finite, topology-free
example needing three symbols. Each individual catalogue is far from
its own reflection. The ambiguity concerns two **different** catalogues.

### What the two full lists can tell us

As a diagnostic, give one examiner both scalar estimate lists $A,B$.
For each orientation $s$ compare the sorted $A$ and sorted $sB$.
The sign fits the scalar model exactly when their maximum coordinate
discrepancy is at most $T$, provided each estimate's individual error
interval intersects $[-4,4]$. Necessity follows by sorting. For
sufficiency the two corresponding intervals overlap, and each meets
the weight range. The three intervals have a common point, independently
at every rank.

If both orientations fit, $\rho\le T$. Indeed, the alternative fit gives
$|A_{(i)}+(sB)_{(N+1-i)}|\le T$ for the true orientation $s$.
The two estimation errors add at most another $T$. Conversely if
$\rho\le T$ and $T>0$, let $x$ be sorted and $y$ its sorted reflection.
Use reports $A=x+E_A(y-x)/(2T)$ and $B=x+E_B(y-x)/(2T)$ in the same
frame. Both are admissible, sorted and in range. The discrepancy
between $A$ and the sorted reflection of $B$ is $(x-y)/2$ in signed
coordinates. Both orientations fit. The alternative may use a different
catalogue. This last converse concerns independent scalar errors without
a promise on alternatives. It does not say every such error can be
generated by a raw product, or that other prime pairs are useless.

[Lean](AnonymousFrame.lean) verifies uncrossing, midpoint, decision,
separation and cube inequalities, the Boolean path contradiction and
the implication from a common transcript to a message lower bound.
The covering theorem and its application, model construction, calculus,
interval computations and extraction remain outside Lean. See the
[FormalGen record](verify234.json) and [replay](UNLABELED234.md).

carrier: catalytic_tape
geometry: opposite signed ranks embed an antipodal cube into unordered Gaussian products
tape-native loop: measure opposite angles, sort the estimates, send one symbol and check orientation
repro: bash ../compass_cpu.sh verify234.py --check
hardware dependency: none
