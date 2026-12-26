# E27 · One direction can be silent for hundreds of coefficients

Research-Gate: diagnostic conditional theory. [Test](REPORT.md) · [Frozen plan](PLAN.md) · [Exact compiler](geometry27.py) · [Independent checks](verify27.py) · [Lean scope](Shell.lean)

## The high-dimensional body

Fix an imaginary quadratic field of fundamental discriminant $-d$ as in the release. Its class group has order $h=2n+1$ and a prime above 2 generates it. Pair each class with its inverse and each nontrivial character with its conjugate. A blend is $w\in\Delta^{n-1}$. In the folded orbit order let
$$C_{ij}=\cos(2\pi ij/h),\qquad b_i=\sum_{j=1}^n C_{ij}w_j,\qquad 1\le i\le n.$$
At an unramified split prime in pair $i$, $a_p/2=b_i$. The $b_i$ are also the Chebyshev moments of the mixture supported on $\cos(2\pi j/h)$.

Summing roots of unity gives $C\mathbf1=-\mathbf1/2$ and $C^2=hI/4-\mathbf1\mathbf1^\top/2$. Thus the body in the $b$ coordinates has one affine equality and $n$ facet constraints,
$$\sum_i b_i=-1/2,\qquad w_j=\frac2h\left(1+2\sum_i C_{ij}b_i\right)\ge0.$$
This change of coordinates preserves distinguishability when applied to the questions and measurements too.

## Two ways to order the measurements

A shell of norm $m$ groups all ideals of that norm. Write $r_i(m)$ for the number of integer vectors giving $m$ in reduced form $Q_i$, with $Q_0$ principal. The units $\pm1$ pair opposite vectors. Nonprincipal inverse classes contribute equally by conjugation. In the [class convention](../menu/LAW.md),
$$a_m/2=r_0(m)/4+\sum_{i=1}^n r_i(m)b_i/2.$$
For every selected form $Q=(a,b,c)$ and $m\le8$, $4aQ(x,y)=(2ax+by)^2+d y^2$ forces $y=0$. It suffices to check $m=ax^2$ for the design. The independent grader enumerates all vectors. In contrast the $k$th moment reads the single coordinate $b_k$ directly.

For a linear question $q$, collect the rows in a summary into $R$ after removing known offsets. Exact determination on **all** blends is equivalent to
$$q\in\operatorname{rowspan}\begin{pmatrix}\mathbf1^\top\\R\end{pmatrix}.$$
One direction is immediate by substitution. For the reverse, find $v$ with $\mathbf1^\top v=0$, $Rv=0$, $qv\ne0$, and $\|v\|_1=1$. Exact elimination constructs this vector when the inclusion fails. Take
$$w^\pm_j=1/n\ \pm\ (Cv)_j/(2h).$$
These are strictly positive because $|(Cv)_j|\le1$ and their changes sum to zero. They realize $b^\pm=-\mathbf1/(2n)\pm v/8$. The target gap is $|qv|/4$. Every point on the segment between the two rivals shares the summary. The minimum number of radius-$\epsilon$ intervals covering the possible scalar answers on this record is at least
$$\left\lceil\frac{|qv|}{8\epsilon}\right\rceil.$$
Taking the base-two logarithm measures remaining uncertainty at that resolution. This is a witness bound. The [minimax formula](../amplitude/LAW.md#6-prediction-for-a-different-experiment) can be sharper. A particular boundary state could have less ambiguity.

The span test is invariant under any invertible recombination of retained rows. Changing the order in which they become available changes the sequence of subspaces. That is why a high cosine moment can be cheap in norm order.

## A prediction far past the design window

Write $c=(d+1)/24$ and use the two forms
$$Q_A=6x^2+xy+cy^2,\qquad Q_B=6x^2+5xy+(c+1)y^2.$$
For $0\le b\le a\le c$ and $y^2\ge1$, subtracting $c$ from the general form gives
$$(a-b)x^2+b(x^2+xy+y^2-1)+(c-b)(y^2-1)\ \ge\ 0.$$
The middle parenthesis is nonnegative by integrality and positive definiteness of $x^2+xy+y^2$. [Lean checks the floor](Shell.lean). At $y=0$ both forms count exactly the same vectors. At $m=c$, only $Q_A$ gains $(0,\pm1)$, with no other nonhorizontal solutions since $a>b$ and $c>b$ in these cases. Thus for $v=(e_A-e_B)/2$ the two strictly positive blends agree on all coefficients through $c-1$ and differ in $a_c/2$ by $1/8$. This holds whenever the class and form hypotheses hold. Another direction can also affect shell $c$, so it need not solve the general decoding problem.

At norm 6 the two classes contribute $A+B$ where $A,B$ denote their normalized prime answers. The same long prefix fixes the sum, permits a gap $1/8$ in either answer, and permits a gap $1/4$ in their difference. At $\epsilon=2^{-16}$ this gives zero bits for the sum and at least 12, 12 and 13 bits for the other three questions respectively. The witnesses use one shared direction. These bits cannot be added as if independent.

## Compiling a shell identity into complex readings

The [E26 derivation](../amplitude/LAW.md) supplies $F(t)=H(t)L(1/2+it)$, its real even inverse $f(u)$, period $4\pi$, the other-period bound and omitted-height bound $D_J$. Put $\alpha=\sqrt d/(2\pi)$ and $u=\log(-\alpha\log z)$. Then
$$g(z)=\frac{e^{-u/2}f(u)-z}{2z^2}=\sum_{k\ge0}(a_{k+2}/2)z^k.$$
Suppose elimination returns an offset plus $\sum_k c_k [z^k]g$. With $r$ larger than the degree, the Lagrange basis $L_i$ at $z_i=i\,2^{-b}$ gives weights $\lambda_i=\sum_k c_k[z^k]L_i$. They reproduce every term through degree $r-1$. From $|a_m|\le m$, with $K=r+32$, the omitted series costs at most
$$\sum_{m=r}^{K-1}\frac{m+2}{2}\left|\sum_i\lambda_i z_i^m\right|
+\sum_i\frac{|\lambda_i|z_i^K(K+2-(K+1)z_i)}{2(1-z_i)^2}.$$
The last expression sums a geometric series and its derivative. Weight each inverse-transform error by $|\lambda_i|e^{-u_i/2}/(2z_i^2)$. Combine all uses of a common real or imaginary component before multiplying the resulting absolute weight by its input error. [The design](design27.py) uses ball arithmetic, rounds bounds outward in units of $2^{-160}$ and reserves one percent of tolerance for final rounding. These are sufficient envelopes. Neither a wide envelope nor a refusal proves that the raw record is insufficient.

## A new deduction for the next test

For this one exchange the wave difference is one quarter of the difference of the two half Epstein zetas in the [E19 expansion](../critical/source.py). Both constant terms cancel because the leading coefficients agree. With $s=1/2+it$, $y=\sqrt d/12$, $X=2\pi y$,
$$\Delta L(s)=\frac{\pi^s6^{-s}y^{1/2-s}}{\Gamma(s)}
 \left[\sqrt3 K_{it}(X)+R(t)\right],\qquad
 |R(t)|\le \frac{10e^{-5X}}{(1-e^{-X})^2}.$$
Indeed the angular factor $\cos(k\pi/6)-\cos(5k\pi/6)$ is $\sqrt3$ at one and vanishes at two, three and four. The divisor sum has magnitude at most $k$. The [integral for the Bessel function](https://dlmf.nist.gov/10.32.E9) and $\cosh v\ge1+v^2/2$ give $|K_{it}(kX)|\le e^{-kX}\sqrt{\pi/(2kX)}\le e^{-kX}$ here. Sum $2k e^{-kX}$ from five. Subtraction also removes the apparent pole at zero. The [gamma identity](https://dlmf.nist.gov/5.4.E4) makes the leading magnitude $\sqrt{\cosh(\pi t)/2}\,|K_{it}(X)|$. Rectangular errors require its phase too.

This is a post-study prediction mechanism. The first unequal norm grows as $d/24$, whereas the argument governing the first harmonic grows as $\pi\sqrt d/6$. Test the latter on fresh fields before reading waves. A prediction for a known exchange alone does not establish identifiability when the other weights can also move.
