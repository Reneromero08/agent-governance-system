# E24 · What survives a change of language?

Research-Gate: diagnostic conditional theory for a single frozen test. No tuning or promotion.

[Protocol](PLAN.md) · [Reader](reader.py) · [Numerical audit](scores.json)

## 1. Measuring an action without observing pure modes

Let $n$ multiplicative sources give real coefficients on a set of pairwise distinct primes. Normalization is multiplicative across distinct factors. For example, dividing a degree-two prime coefficient by two requires dividing products by four. The combined source need not be multiplicative.

Each column of $W$ gives the unknown positive weights of one of $n$ calibration sources, with column sum one. An experimental state is a mixture $\lambda\in\Delta^{n-1}$ of **these** sources. Its physical weights are $W\lambda$. This experiment uses the inner simplex $\operatorname{conv}(W)$, which need not cover the pure simplex. The observer never sees $W$. It does have stable column identities.

Let $B$ contain the pure responses to $n$ auxiliary primes and $D_x$ the diagonal matrix of pure responses to another prime $x$. The measured tables $A$ and $A_x$ are evaluations across anonymous sources,

$$A=BW,\qquad A_x=B D_x W.$$

Invertibility of $A$ implies invertibility of both factors. Define the operator $T_x=A^{-1} A_x=W^{-1} D_x W$. Any feature $y$ measured on the same calibration sources has row $r_y=b_y W$. Whenever the pure product relation applies,

$$r_{xy}=r_y T_x.$$

No $xy$ observation is needed, including during calibration. The auxiliary products $ax$ are paid inputs. This transports a relation across features. It does not make prime multiplication valid on averages. Entrywise multiplication of the mixed rows drops a within-mixture covariance, exactly the defect in [E23](../faces/REPORT.md).

An invertible linear recombination of the auxiliary features cancels from $T_x$. Changing the calibration coordinates by $G$ sends $T_x$ to $G^{-1}T_xG$, $r_y$ to $r_yG$ and state coordinates to $G^{-1}\lambda$. The product prediction is covariant, and every predicted scalar on the same state is unchanged. All the $T_x$ commute under the model. Commutation alone allows false laws. Two diagonal matrices commute whatever values a third table has. This is why we hold out the product itself.

## 2. Only a quotient of the questions matters

Let $H$ have a row of ones and the baseline wave functionals on the anonymous sources. The uncertainty directions of an exact record are $K=\ker H$, restricted by nonnegativity. For an interior point, small moves in every direction of $K$ are feasible. A linear question $c$ is exactly settled on every fiber if and only if it annihilates $K$. Thus

$$\mathbb R^{1\times n}/\operatorname{row}(H)\ \cong\ K^*.$$

To settle a family of future rows $F$, any added measurements must span their restrictions to $K$. The dimension of that restricted span is a lower bound even for a sequential policy that decides each linear query from the exact transcript. Follow the path of an interior point. If the added rows leave a direction that changes a target, a sufficiently small move along it follows the same path and changes that target. Availability of a spanning set of legal rows is a separate requirement.

Here $K$ is one-dimensional. For $d\ne0$ spanning it, any one row $c$ with $cd\ne0$ suffices algebraically. The ratio

$$\gamma(f,c)=\frac{fd}{cd}$$

is both independent of the scale of $d$ and invariant under the joint coordinate change above. It is the unique coefficient of the new reading in the exact expansion of $f$ in the old readings and $c$. It quantifies amplification of the new measurement's error. The other coefficients matter when the baseline also has error. This explains why maximizing exposure on a pair need not minimize worst-case uncertainty. A calibrated prime or another critical-line height can be just as decisive.

A missing direction in the underlying modes can be invisible to every offered product. For example, two modes that agree on every offered prime also agree on every squarefree product of those primes. For unramified quadratic characters there is a useful converse. If the joint prime signs distinguish every mode, the indicator of a realized pattern $s$ expands as $\prod_p (1+s_p v_p)/2$, where each $v_p$ is a column of signs over modes. Thus all squarefree products together span every function on the modes. If the constant and the single primes already span a hyperplane, some distinct pair must leave that hyperplane. Otherwise $v_p^2=1$ and all pair products lie in it, so the span would be an algebra containing all the indicators. This converse requires all distinct pairs and the stated sign model. Our menu is bipartite and our baseline contains wave readings.

## 3. A real collision at finite precision

The released matrix $\widehat H$ uses integer centers on a $1/S$ grid for $S=2^{68}$. The reader checks a nonsingular minor for the true matrix by interval inversion and computes an integer generator $d$ of the rounded kernel. The constant row makes the positive and negative parts have the same mass $m$. The normalized parts $\lambda_+=d_+/m,\lambda_-=d_-/m$ are disjoint mixtures. Every rounded baseline reading agrees. Each true response is within $1/S$ of the common center. At the deployed error $\epsilon=2^{-32}$ they have a shared admissible transcript. Neither side needs to be a pure mode.

For an extra predicted row with integer center $v$ and componentwise radii $e$, both in units of $1/S$, the response gap is at least

$$\frac{(|vd|- e|d|)_+}{m S}.$$

The strict comparison with $2\epsilon$ rules out any shared reply. The worst-case residual Hartley entropy of the particular binary question then falls from one bit to zero. A failed lower bound by itself establishes no collision. A common reply requires a separate upper bound. A numerical question $f$ cannot be answered to error $\delta$ on both sides if its true gap exceeds $2\delta$. Resolving a pair alone says little about all other points of the simplex.

## 4. A uniform certificate

The reader uses Arb interval linear solves with a preconditioner for $A T_x=A_x$, then interval matrix multiplication for $r_y T_x$. It encloses predicted rows by integer centers and outward radii. Eight additional auxiliary primes per multiplier check consistency. The proposed decoder is computed on centers and rounded to dyadic coefficients of denominator $Q=2^{68}$. For one target let $a$ be the resulting integer coefficient row, $v_f,e_f$ the integer target bounds, and $V,E$ the stacked bounds for the baseline and new channel. A sufficient upper bound on absolute error, in units of $1/(QS)$, is

$$\max_j\bigl(|(aV-Qv_f)_j|+Qe_{f,j}+\sum_i|a_i| E_{ij}\bigr)
 +S\epsilon\sum_{i>0}|a_i|+Q.$$

Every mixture is positive with unit mass, so a maximum over vertices bounds the entire simplex. Row zero is exact normalization. The last unit covers rounding the reported prediction. The final comparison with the budget uses integers. Checks against independently measured rows allow their additional one-unit enclosure. These finite numerical certificates rely on the supplied arithmetic model and on the integrity of acquisition and interval routines.

## 5. The obstruction that remains

If an unseen prime never participates in any measured relation, multiplicativity by itself says nothing about the values of that generator. Assigning different values there and extending multiplicatively gives a counterexample in the unconstrained multiplicative class. This argument makes no assertion that the extensions are genuine class or Dirichlet characters. Learning what forces the generator under stronger arithmetic and wave constraints remains the larger problem. The operator calculation pays for coupled calibration and for stable source identities.
