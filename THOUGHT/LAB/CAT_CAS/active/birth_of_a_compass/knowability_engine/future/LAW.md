# E22 · What can a recorder safely forget?

Research-Gate: diagnostic theory and frozen arithmetic test. No tuning, promotion or changes to stopped lanes.

[Study](REPORT.md) · [Integer checks](audit22.py) · [Prime certificates](spans.json) · [Lean statements](Future.lean)

## A quantitative version of safe forgetting

The weights $x$ form a probability simplex on $n$ calibrated modes. The 80 complex samples give $Vx$ in 160 real coordinates before error. A future question is $c^\top x$ with $|c_i|\le1$. This includes subset mass, newly defined field totals and normalized prime coefficients. The question class is supplied. The grouping is withheld from the writer.

Two mixtures $x,y$ admitting a common record will receive identical answers to any fixed question. Which question exposes the most loss?

$$\sup_{|c_i|\le1}|c^\top(x-y)|=\|x-y\|_1,\qquad
\sup_A|x(A)-y(A)|=\tfrac12\|x-y\|_1.$$

Use the signs of the differences for the first equality and the set of positive differences for the second. The second uses unit total. The worst error of an optimal decoder allowed to answer each question separately is half the largest compatible-set diameter in the corresponding metric. A shared record forces this error on one of the two mixtures. Conversely take the midpoint of the infimum and supremum of the requested quantity over the compatible set. Use suprema if maxima are unavailable. Requiring a single reconstructed mixture for all questions is stronger. E22 provides one.

For questions given by rows of $P$, the corresponding diameter is the supremum of $\|P(x-y)\|_\infty$ over pairs admitting the same record. This extends the board's [safe forgetting criterion](../../../riemann_holtz_2612/observer_minimum/FORGET.md) to approximate answers.

## Continuous dimension

Apply the classical [topological Radon theorem](https://resources.mpi-inf.mpg.de/departments/d1/teaching/ss11/TopologicalMethods/Notes/lecture2.pdf). Assume a deterministic recorder has a continuous intermediate representation in at most $n-2$ real dimensions, followed by arbitrary processing. Zero-error input is legal. On the unit sphere in $\{h:\sum_i h_i=0\}$ send $h$ to the representation of $h^+/\|h^+\|_1$. This map is continuous on a sphere of dimension $n-2$. Borsuk–Ulam gives two antipodes with equal images. Their normalized positive parts have disjoint supports. They have distance two in $\ell_1$. A late subset can force error at least $1/2$ and a signed contrast at least one.

**Even the tested prime questions suffice to force the full dimension.** Use the 256 normalized prime rows as $P$, or use the 768 sign indicators instead. Append a normalization row to form $M$. For a fitted left inverse $B$ let $B_0$ omit its last column. Assume

$$\|I-BM\|_1\le d<1,\qquad \|B_0\|_{\infty\to1}\le C.$$

The first norm is maximum column sum. Writing $h=(I-BM)h+B_0Ph$ for any zero-sum $h$ gives

$$(1-d)\|h\|_1\le C\|Ph\|_\infty.$$

On the antipodal pair the forced error is at least $(1-d)/C$. The [span check](span.py) rounds $B$ with 48 fractional bits and computes the defect with integer products. It charges one unit at scale $2^{62}$ per uncertain prime coefficient times the absolute entry sum of $B_0$. Sign indicators are exact. For $C$ take the smaller of the absolute entry sum and the upward-rounded square root

$$\sqrt{m\sum_{i,j}|(B_0B_0^\top)_{ij}|},$$

where $m$ counts questions. To verify, dualize the output norm with signs. An input of maximum norm one has Euclidean norm at most $\sqrt m$. The squared Euclidean norm of the transposed map on the signs is at most the absolute Gram sum. Apply Cauchy–Schwarz.

| Forced error, rounded down | A | B |
|---|---:|---:|
| Prime coefficients divided by two | 0.011512 | 0.003153 |
| Sign-sector masses | 0.006631 | 0.003552 |

Each value exceeds $1/8192$. Hence the minimum continuous dimensions are **104 and 146** on these panels for either bank at this accuracy. The upper construction has $n-1$ affine outputs before clipping and quantization. The lower bound permits arbitrary continuous encoders. It does not bound the dimension of a discontinuous digital code, the number of samples, or the cost of answering one question. The margins concern the complete banks. Exact ranks of shorter prefixes do not certify their noise margins.

## A distinct bound on finite bits

Any fixed-width record answering every bounded signed contrast to error $\epsilon$ has cells of $\ell_1$ diameter at most $2\epsilon$. Use the closure $C$ of a cell in the $d=n-1$ dimensional simplex $\Delta$. Its difference set lies in $\epsilon(\Delta-\Delta)$ because the positive and negative parts each have mass at most $\epsilon$. The [Brunn–Minkowski inequality](https://sites.math.washington.edu/~rothvoss/lecturenotes/AsymptoticConvexGeometry.pdf) for $C,-C$ gives

$$2^d\operatorname{vol}(C)\le\operatorname{vol}(C-C)
 \le\epsilon^d\binom{2d}{d}\operatorname{vol}(\Delta).$$

To see the binomial factor, drop the last coordinate of $\Delta$ to obtain the standard simplex in $\mathbb R^d$. In a sector of its difference body with $j$ positive coordinates, the positive and negative coordinates each independently have total magnitude at most one. Its volume is $1/(j!(d-j)!)$. Sum over the $\binom dj$ sectors for each $j$ and divide by $1/d!$. The sum of squared binomial coefficients is $\binom{2d}{d}$.

The closed cells must cover the simplex. With no packet-dependent side information the bit count obeys

$$b\ \ge\ \left\lceil\log_2\frac{(2/\epsilon)^d}{\binom{2d}{d}}\right\rceil.$$

At $\epsilon=1/8192$ this is 1,253 or 1,757 bits. This lower bound applies to the whole family of contrasts. The finite prime bank alone has a separate dimension result.

## Integer upper certificate

The [writer](writer.py) fits the minimum-norm affine map from the anonymous columns to individual mode indicators. It rounds the first $n-1$ rows at $Q=2^{56}$. The final row is the normalization row minus their sum. Denote the integer rows by $W$. The [E20 enclosures](../entropy/LAW.md) give each real and imaginary center one unit of uncertainty at $S=2^{68}$. Each measurement error lies in a complex disk of radius $2^{-32}\max(1,|F_t|)$. For both components use the outer bound in integer units

$$e_t=1+\left\lceil\max\{S,\max_i(|X_{ti}|+|Y_{ti}|+2)\}/2^{32}\right\rceil.$$

For the augmented integer column matrix $Z$, the maximum column sum of $|WZ-QS I|$ bounds the residual on the simplex. To bound noise use $A=W_{\text{without bias}}\operatorname{diag}(e)$. Take the smaller of the absolute entry sum of $A$ and the Gram bound above with $m=160$. Add the residual and divide by $QS$. The [integer audit](audit22.py) reconstructs these bounds without the fit. The resulting estimate sums exactly to one.

Clip negative entries and normalize the positive ones. Negative mass of magnitude $a$ reduces distance to any legal mixture by exactly $a$ when clipped. Renormalization moves the result by exactly $a$. Thus the joint error cannot increase.

For this probability vector $v$, floor the entries of $Kv$, distributing the remaining $r$ units to the largest fractional parts. If $t$ is the sum of the selected parts, the average of the selected fractions is at least the global average. Therefore $t\ge r^2/n$ and the rounding cost is

$$2(r-t)/K\le2r(n-r)/(nK)\le n/(2K).$$

We take the smallest integer denominator clearing this sufficient bound. Encode the resulting counts $u_i$ as a weak composition of $K$. The $n-1$ bar positions $b_j=j-1+\sum_{i=1}^j u_i$ have combinatorial rank $\sum_j\binom{b_j}{j}$. The [reader](late.py) inverts the rank greedily. There are $\binom{K+n-1}{n-1}$ states. The reported size is the fixed-width binary capacity. JSON transports the rank as a decimal integer.

## Formal boundary

[FormalGen](kernel.json) verified six [Lean statements](Future.lean) and rejected a mutated statement. The list lemmas prove the contrast bound and attaining signs for integer errors, covering rational records by scaling. The rounding lemma assumes the selected-remainder inequality after common scaling. Two more implications concern a shared answer and an inverse-gap contradiction. The external geometric theorems, analytic enclosures and experimental code remain outside Lean. The [replay](replay.sh) checks the computational receipts.
