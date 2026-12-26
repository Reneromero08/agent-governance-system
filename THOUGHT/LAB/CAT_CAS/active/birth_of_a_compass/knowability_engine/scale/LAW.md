# Recovering the scale and testing the arithmetic relationship

**Knowability Engine E6 · Mathematical argument**

Research-Gate: diagnostic theory. The motivating counterexample is a pair of different character waves with identical relative phase. No optimization or priority claim.

## Two questions that phase cannot separate

For a positive primitive integral binary quadratic form $Q$ of discriminant $-d$, count opposite vectors once. Write
$$
S_Q(y)=\tfrac12\sum_{v\in\mathbb Z^2\setminus\{0\}}e^{-yQ(v)},\qquad
L_Q(s)=\tfrac12\sum_{v\ne0}Q(v)^{-s},\qquad A_d=2\pi/\sqrt d.
$$
Take any nonzero real linear combination $S$ of such rows of the **same discriminant**, with corresponding $L$. The series for $L$ converges absolutely for $\Re s>1$. We study its continuation through real heat values $S(y)$ on $y>0$.

1. The reflection center of the filtered log heat signal determines $d$ for *every* such combination. Even an infinite record of relative phase modulo sign, where defined, cannot tell which character coefficients were used.
2. A stronger test compares the entire shapes. For a maximal order and a smaller order of conductor $f$, a finite sum of dilations of the first wave gives the second exactly if the class weights pull back up to a common multiple **and** the parent is a simultaneous eigenvector at every conductor prime. Allowing arbitrary positive real dilations does not enlarge this set.

The first result explains why scale can be read while the second is still in doubt. The second gives two ways for an apparently natural relationship to fail.

## A signal with a unique center

Poisson summation gives
$$
1+2S_Q(y)=\frac{A_d}{y}\left(1+2S_Q(A_d^2/y)\right).
$$
Indeed the Gram matrix has determinant $d/4$, and in dimension two its adjugate is obtained by the integral quarter-turn. This is the binary case of the [Epstein theta transformation](https://projecteuclid.org/journals/illinois-journal-of-mathematics/volume-23/issue-1/Real-zeroes-of-Epsteins-zeta-function-for-ternary-positive-definite/10.1215/ijm/1256048314.pdf#page=1).

At small $y$ a half-theta row has a density term $A_d/(2y)$ and constant $-1/2$ plus an exponentially small remainder. With the coefficient of $S(y/2)$ fixed to 1, eliminating the two terms determines the other taps uniquely. Use
$$
H(x)=e^{x/2}\big[S(e^x/2)-3S(e^x)+2S(2e^x)\big].
$$
For a full theta row, weighting by $e^{x/2}$ makes the Poisson identity a reflection about $a=\log A_d$. After weighting, the three taps act with coefficients $(\sqrt2,-3,\sqrt2)$ at shifts $(-\log 2,0,\log 2)$, so the operation preserves that reflection. The omitted zero-vector term is killed. In particular $H(2a-x)=H(x)$ independently of the real class weights. The observer can derive the half-weight by equating the two scaled outer taps.

At both ends $H$ decays faster than any exponential in $|x|$. A nonzero heat series has a first nonzero coefficient, and at large positive $x$ its slowest surviving term comes from $S(e^x/2)$. Thus $H$ is nonzero. Two different reflection centers would give it a nonzero period, impossible with this decay. Integrating paired points now gives the exact continuous identity
$$
a=\frac{\int_{\mathbb R} x\,H(x)^2\,dx}{\int_{\mathbb R} H(x)^2\,dx}.
$$
Absolute value in place of the square also works. Squaring is a simple nonnegative polynomial choice, with no asserted optimality. Multiplying the entire trace by any nonzero real constant leaves the center unchanged. This result concerns a continuous integral. The discrete grid in [the test](PLAN.md) is an approximation, without a uniform guarantee for arbitrary mixtures.

A parent at $D$ and a child at $Df^2$ have centers differing by $\log f$. An unknown common clock multiplier cancels. Replacing $S_j(y)$ by $S_j(c_j y)$ shifts its center by $-\log c_j$, so an independently drifting pair measures $f c_{\rm child}/c_{\rm parent}$. A field change can also masquerade as a scale change. No claim about the underlying order can dispense with the measurement assumptions.

## Recovering the complex plane from real inputs

Using the positive Fourier sign and $s=1/2+it$,
$$
\widehat H(t)=\int_{\mathbb R}H(x)e^{itx}\,dx
=(2^s-3+2^{1-s})\Gamma(s)L(s).
$$
The corresponding Mellin identity holds by absolute convergence on the right, then by continuation using the decay of the filtered signal. The filter factor $2\sqrt2\cos(t\log2)-3$ never vanishes for real $t$. Since $e^{-ita}\widehat H(t)$ is real, wherever both responses are nonzero the doubled phase of the child relative to the parent is
$$
\left(\frac{\widehat H_c(t)/|\widehat H_c(t)|}
{\widehat H_b(t)/|\widehat H_b(t)|}\right)^2=e^{-2it\log f}.
$$
For $1\le f\le B$, $B>1$, the height $t=\pi/(2\log B)$ puts the candidate phases on a semicircle without aliasing. For integers up to $B$, the smallest angular gap is $2t\log(B/(B-1))$ when $B$ is integral. Nearest-angle decoding tolerates strictly less than half that gap in the doubled phase. This charges precision. Two nearly vanishing readings cannot support a uniform absolute-error guarantee. An arbitrary real mixture in dimension at least two can even annihilate one chosen critical value, since all completed values lie on one real line.

**The scope of the ambiguity matters.** The identity uses the phase modulo sign wherever defined. Zeros, magnitudes, sign changes and full complex readings can give more information. A same-discriminant character swap preserves the phase law at every mutual nonzero point. An exact null at one frequency is an abstention at that frequency. The energy center of the whole signal does not have this single-frequency failure.

## The finite dilation criterion

Fix a negative fundamental discriminant $D<-4$. Let $f$ have odd prime factors unramified in $D$. Take real weights $X$ on proper classes of the maximal order and $Y$ on proper classes of order conductor $f$. Symmetrize the weights under inversion throughout. Inverse classes have identical theta rows, so their antisymmetric part cannot be identified. Denote the nonzero positive-index heat series by $F$ and $G$, and the class map by $\pi$. The [form and ideal facts](../conductor/LAW.md) and [class-character theta theory](https://mast.queensu.ca/~kani/papers/2013K.pdf#page=2) are background.

At a split prime $p$, if $u$ is a prime class above $p$, put
$$
(T_p X)(h)=X(uh)+X(u^{-1}h).
$$
For an inert prime put $T_p=0$. Call a wave an eigenvector here only for the listed operators. It need not be an eigenform at all primes.

**Claim.** For a finite set of positive real scales $R$ and real coefficients $b_r$, an identity
$$
G(y)=\sum_{r\in R} b_r F(ry)\quad (y>0)
$$
is possible precisely when $Y=c X\circ\pi$ for some nonzero $c$ and $T_p X=\lambda_p X$ for all $p\mid f$. After equal scales are combined and zero terms removed, every scale is an integer divisor of $f^2$. The coefficients are unique.

### First eliminate all noninteger scales

The union of the finitely many exponent progressions is locally finite. A first nonzero exponential in a difference cannot vanish identically, as one sees by sending $y$ to infinity. Thus one can compare coefficients at each real exponent.

Suppose $r$ is the least noninteger scale remaining. Choose an arbitrarily large prime $q$ at which $F$ has nonzero coefficient. These exist by [prime representation in each primitive form class](https://www.math.utoronto.ca/~ila/Cox-Primes_of_the_form_x2%2Bny2.pdf#page=200). Choose $q$ larger than all denominators greater than one among the rational numbers $r$ and $r/t$ for other scales $t$. Then $rq$ is nonintegral and a term from another scale $t$ could occur there only if $r/t$ were a positive integer. This would require a smaller noninteger scale. The lone nonzero term contradicts the integral spectrum of $G$. This argument was suggested during independent Sol review.

### Then compare just two types of coefficients

Choose a split prime $q$ larger than all the integer scales and coprime to $Df$, representing any prescribed child class $h$ up to inversion. At index $q$ only the unit dilation can contribute. The two conjugate ideals give
$$
2Y(h)=2b_1 X(\pi h).
$$
This determines the pullback and forces $c=b_1\ne0$. At $pq$ with $p\mid f$, a primitive child row has zero coefficient. Its reduction modulo $p$ has just one zero line, and the lifted norm on that line is divisible by $p^2$ as in [the sublattice proof](../conductor/LAW.md). The only possible contributing dilations are 1 and $p$. Taking $b_p=0$ when absent, ideal multiplication gives
$$
0=2b_1(T_p X)(\pi h)+2b_pX(\pi h).
$$
The class map is onto. Thus $\lambda_p=-b_p/b_1$. Equivalently a nonzero two-row determinant of $X$ and $T_p X$ rules out every finite dilation fit. The argument chooses representative primes **beyond any proposed finite support**. It does not claim two preselected numerical readings defeat every unrestricted interpolation.

### Construct the only possible response

Write $U_p F(y)=F(py)$ and $\chi_p=\chi_D(p)$. On the parent simultaneous eigenspace the terms supported away from $p$ are $(1-\lambda_p U_p+\chi_p U_p^2)F$. This follows by counting the powers of the two split ideals, or the single inert ideal of norm $p^2$. A first primitive restriction adds $(p-\chi_p)U_p^2 F$ to the part away from $p$. Each further restriction adds $p U_p^2$ times the preceding wave to that same part away from $p$. The [descent count](../conductor/LAW.md) applies class by class. Operations at distinct primes commute, since their ideal factors and coprimality conditions are independent.

Consequently $G=c\prod_{p^e\parallel f} P_{p,e}(U_p)F$, with
$$
P_{p,e}(u)=
(1-\lambda_p u+\chi_p u^2)\sum_{j=0}^{e-1}(p u^2)^j
+(p-\chi_p)u^2(pu^2)^{e-1}.
$$
Its top exponent is $2e$. Distinct dilations of a nonzero heat series are linearly independent by the first nonzero exponential at the smallest surviving scale. This proves both sufficiency and uniqueness. Taking Mellin transforms gives the identical statement for multipliers $\sum b_r r^{-s}$ of the infinite Dirichlet series. The conductor here describes the order. The primitive automorphic representation can stay the same.

## What is machine-checked?

[Lean](Pairing.lean) and [the FormalGen receipt](kernel.json) cover the tap calculation, the reflected finite moment identity, normalized coefficient forcing assuming coverage at arbitrarily large representative primes, and the two-row obstruction for any integer support bound. The analytic continuation, Poisson identity, prime existence, real-scale exclusion and arithmetic converse are written arguments. Sol reviewers examined scale drift, pointwise precision, integral-lattice cutoff assumptions and the finite dilation criterion. The graph led back to the Canon's phase-balance question. This analysis does not prove a new theorem about the zeros of all $L$-functions or establish priority for the characterization.
