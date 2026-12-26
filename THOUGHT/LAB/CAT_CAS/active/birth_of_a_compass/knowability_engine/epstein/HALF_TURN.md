# Which phase should the gas observer measure?

Research-Gate: diagnostic deduction from signed coefficients with one direct falsification check. No frequency fitting or speed claim.

The [odd-spectrum classification](REPORT.md) leaves three types of two-way ambiguity. We can now prescribe a phase intervention for all three. Compare the absolute gap between the two normalized, uncompleted series. Restrict each query to $\Re s\ge\beta>1$.

| Odd data leave these possibilities | Best possible separation | Why |
|---|---|---|
| $Q_c,D_{4c-1}$ for even $c$ | Attained at $\beta$ | The omitted slice has one sign |
| $Q_1,D_3$ | Attained at $\beta$ | The difference is $2\cdot4^{-s}Z_{Q_1}$ |
| $D_1,D_4$ | A supremum approached by phase alignment | The difference has both signs |

## The square breaks the real-axis rule

Let $A(s)$ denote the odd part of the normalized square series. Even-norm points are a copy of the square lattice scaled in norm by 2, hence $A=(1-u)Z_{D_1}$ with $u=2^{-s}$. Therefore

$$
Z_{D_1}-Z_{D_4}=u\frac{1-2u}{1-u}A(s).
$$

Put $r=2^{-\beta}$. The exact supremum over the allowed half-plane is
$$
M_\beta=r\frac{1+2r}{1+r}A(\beta).
$$

To see this, fix $|u|=\rho\le r$. The squared magnitude of the fraction is
$(1+4\rho^2-4\rho z)/(1+\rho^2-2\rho z)$ with $z=\cos(t\log2)$. Its derivative in $z$ has sign $2\rho^2-1<0$. The maximum occurs at $u=-\rho$. The resulting bound $\rho(1+2\rho)/(1+\rho)$ increases with $\rho$, and $|A(s)|\le A(\beta)$ by positivity.

For sharpness, take a finite odd prefix at $\beta$. Unique prime factorization makes the logarithms of 2 and the odd primes in the prefix rationally independent. The continuous Kronecker flow can bring the phase at 2 arbitrarily close to $-1$ while bringing the others arbitrarily close to $+1$. Absolute convergence controls the tail uniformly. No finite time attains the bound. Equality would require $t\log2$ to be an odd multiple of $\pi$ and $t\log5$ an even multiple, since the odd coefficients at 1 and 5 are positive. This contradicts irrationality of $\log5/\log2$. The distinction matters for finite time or limited frequency. See the Lab's [prime-torus argument](../../../riemann_holtz_2612/PHASE_BALANCE.md).

This supremum gives a sharp absolute-error threshold in the same adversarial model. A separating query exists exactly when $2\epsilon<M_\beta$. At equality the midpoint still defeats every query. It does not give a uniform bound on the time to reach a near-optimal phase.

## A concrete finite question

At $\beta=2$ the real gap is $A(2)/6$, and the supremum is $3A(2)/10$, a factor of $9/5$. The single half-turn $t_*=\pi/\log2$ gives gap $3|A(2+it_*)|/10$. The leading odd coefficient is 1, so $|A(2+it_*)|\ge2-A(2)$. A small rational count proves $A(2)<5/4$. For the square beyond the box of radius 6, the ring of sup norm $k$ contributes at most $8k/(4k^4)$, giving a tail at most $1/36$. The exact partial sum plus this bound is in [the receipt](half_turn.json). Thus the half-turn strictly beats the real point, even without approximating the odd phases. A full turn restores the original local multiplier and cannot beat the real point.

We used these three frequencies directly. There was no search.

| $t$ | Square pair | Delayed pair $Q_8,D_{31}$ |
|---:|---:|---:|
| 0 | 0.188325 | 0.076568 |
| $\pi/\log2$ | 0.312834 | 0.036614 |
| $2\pi/\log2$ | 0.162259 | 0.027480 |

[Direct complex sums](half_turn.py) used all integer points of sup norm 1 through 128. The absolute truncation bounds for the two gaps are $3/128^2$ and $10/128^2$ respectively. Each diagonal form dominates $x^2+y^2$ and $Q_8$ dominates $(x^2+y^2)/2$. Sum the resulting ring bounds with the correct unit normalizations. Floating-point roundoff is separate. These are finite approximations to genuine infinite series. The proof of strict improvement for the square uses only the rational upper bound and triangle inequality.

**Operational lesson.** Even identical odd data can hide two different kinds of lost information. First determine whether the difference is one-sided or signed. One-sided losses certify the real-axis optimum in this model. For signed losses, inspect which local phases can reverse cancellation. Sign changes alone do not guarantee that a particular rotation will work.
