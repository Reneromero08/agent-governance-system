# What does the geometry of information buy us?

**Research note for the Knowability Engine · 24 December 2026**

A shared bit can acquire a different cost without changing its value or its entropy. The cost depends on who must share it and what operations they can use. In one precise tensor model, even a borrowed system of unbounded finite size cannot pay a positive cost difference if it must come back intact and separate. That is the strongest direct consequence I can substantiate for catalysis.

**Verification update.** Lean 4.37.1 and the separate con-ron checker accepted both proof families. Their proof terms share a construction. The bridge from that construction to a workspace bound for the Lab remains open. [See the checks and their limits](#5-what-lean-checked).

## 1. Three claims and their evidence

| Claim | Evidence | Scope |
|---|---|---|
| The abc and ordinary RH arguments share a mathematical construction. | [Lean dependency paths](receipt.json) in Sernau's edition reach the same model-existence theorem through 15 and 6 edges respectively. | The paths establish proof dependence. Neither conclusion is shown to imply the other. |
| A geometric price limits transformations of shared indices. | [Arithmetic tensor geometry](https://mathcommunity.github.io/oai-math-revised/papers/Arithmetic-tensor-geometry-December-11-2026/paper.pdf#page=2), §1.2, Theorem 1.1. | The placement in a Euclidean plane is supplied. The allowed exact transformations are local linear maps. |
| An exactly returned catalyst cancels from this obstruction. | Short derivation below from multiplicativity and monotonicity in Theorem 1.1. | A mathematical consequence of that theorem. The Lab has no verified reduction from its adaptive tape machine to this model. |

Two related mathematical developments matter here. The [Alpöge–Anonymous–Claude release](https://math.mit.edu/~drew/alpoge-anon-claude/) and [Sernau's rewrite](https://github.com/lsernau/abc-lean/tree/6b1a33c1a32933e35fb9584b09ac00f74f4eea16) furnish the proof path we checked. The [OpenAI tensor manuscript](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026) supplies the pricing theorem used here. The dependency trace does not say that Sernau imports the OpenAI theorem.

### The direct connection to catalysis

[Definitions 2.7–2.8 in Tokuhiro Eto’s exposition](https://hexagonmath.org/pdf/2612.04265v3#page=7) explicitly treat catalytic restriction and the monotonicity of spectral quantities. The underlying cancellation principle is already known. The connection to abc and RH is through this mathematical framework. The verified dependency paths do not establish that either proof needs to borrow a catalyst.

### Why reusing the same catalyst is consequential

Write X → Y if one local linear map per party transforms X to Y. The maps may mix all the factors held by their own party. Write D(r) for one shared r-valued index across all parties. Fix a nonzero catalyst C and assume an exact transformation X ⊗ C → Y ⊗ C.

For **every** positive n, ordinary tensor restriction then gives

    X^⊗n ⊗ D(r) → Y^⊗n,       r = tensor rank of C.

Here is a direct derivation.

1. Write C as a sum of r simple tensors. Each party sends its j-th basis vector to the local factor of summand j. Together these linear maps turn D(r) into C.
2. Process the first copy of X with C. The output is Y ⊗ C, so the same C can act on the next copy without touching the previous Y. Repeat n times. Composition and tensoring with identities preserve locality.
3. Contract C against a product of coordinate functionals with nonzero result and rescale once. This leaves exactly the n copies of Y.

For a placement with price scale Δ(S), the price of the extra shared label per copy is at most Δ(S) log₂(r)/n. With a fixed C it tends to zero. In the terminology of [Definition 2.7](https://hexagonmath.org/pdf/2612.04265v3#page=7), catalytic restriction implies asymptotic restriction. The same proof covers a family used once per batch when log₂ r(n) = o(n). Without a bound on rank growth the amortized conclusion no longer follows from this argument. Exact price cancellation in §3 below still holds for each separate instance, however large its catalyst.

This argument is about existence of linear transformations. It does not charge for describing the local maps, implementing the rank decomposition, or executing n steps. The auxiliary shared index can be consumed in the derived construction. The catalyst in the **original** transformation must be reusable. This distinction prevents reading the argument as a constant-workspace machine simulation.

### What the Lean source actually builds

| Step in Sernau’s edition | Output | Why the distinction matters |
|---|---|---|
| [Seed](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Main.lean) | A functional on four labels gives wire distances whose three pairing sums have a unique largest member. | Distances in a weighted tree have their two largest sums tied. One tree cannot reproduce these prices. |
| [Geodesic functional](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Geodesic/Main.lean) | A normed plane and an inequality connecting tensor values, size and reduction at finite places. | This is a geometry of tensor values. It says nothing about the dimension of the physical universe. |
| [Gaussian model](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Gaussian/Main.lean) | Log volumes and filtrations with Gaussian comparison laws. | It provides a way to represent information through geometric relations. |
| [Adelic model](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Model/Adelic/Main.lean) | Lattices at each prime and one height subject to global constraints. | Our proof trace reaches this existence theorem from both abc and RH. |

For four labels the first step gives the strict inequality

    d(0,2) + d(1,3) > max{ d(0,1) + d(2,3), d(0,3) + d(1,2) }.

One can see why no tree fits by stripping off the four terminal branches of the minimal connecting subtree. Each pairing pays the same sum of terminal lengths. Two pairings also cross the central segment twice, so they tie for the maximum. If that segment has length zero all three tie. This is a precise obstruction to a tree representation of prices. It gives no lower bound on a general algorithm that happens to use recursion.

The two notions of restriction require care. Definitions 2.7–2.8 describe ordinary tensors. Sernau defines an [arithmetic relation on tensors with bounds](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/src/New/Seed/Tensor/AsymptoticRestriction.lean). The common mathematics concerns quantities that multiply on independent products and cannot increase under admissible transformations. No claim here identifies those two relations or proves the arithmetic results depend on a catalytic conversion.

## 2. Where the arithmetic enters

An ordinary adelic description gives local views of the same number field. The substantial ingredient here is a model that makes local lattices, information-bearing filtrations and a global height compatible. In the [Waterloo exposition, pp. 5–6](https://www.math.uwaterloo.ca/~mrubinst/alpoge_41_statements/forty-one-theorems.pdf#page=5), a random variable has an information point whose squared length represents entropy. Independent variables give orthogonal directions. The height constrains what local contributions can add up to. Height and squared length have different roles.

In the checked abc proof, the model supplies height scales for an argument controlling a sum of coprime integers by the distinct primes in the product. In the RH proof, it supplies a prime-side inequality that enters the zeta argument. See the [independently stated targets](Locked.lean), [applications](Verify.lean), [axiom reports and second checker receipt](receipt.json). Section 5 gives the scope of the 4.37.1 replay, including the versions for Dirichlet characters and number fields.

The pricing theorem has two layers. The exact constraint already holds over complex tensors. The arithmetic strengthening controls approximations with two kinds of error at once. In the asymptotic version, one error goes to zero relative to the target in Frobenius norm. Each entry of the other error is an integer multiple of 2^q for an integer q ≥ 1. The dyadic approximation uses b fractional bits with b/q tending to zero. Among a subexponential number of summands made from wires by local linear maps, at least one must pay the target price to leading order. This is a bound on a summand under specific hypotheses. It gives no general conversion from wire length to instruction count.

## 3. A cancellation theorem for an exact catalyst

Place parties at a fixed finite set S of planar points with positive diameter. A diagonal index of size d shared by the parties in I costs

    w(I,d) = Δ(I) log₂ d,

where Δ is half the perimeter of the convex hull, the distance for a pair, and zero for one point. Prices of independent indices add. On a unit equilateral triangle the same binary index costs 1 when shared by two parties and 1.5 when shared by three.

**Claim.** Suppose X, Y and C are nonzero finite complex tensors on those parties. At each party allow a local linear map acting jointly on its part of the data and its part of C. Suppose the maps taken together send X ⊗ C exactly to Y ⊗ C. Then H(Y) ≤ H(X) for each compatible spectral functional H in Theorem 1.1.

**Proof.** Fix one functional throughout. A nonzero tensor has a nonzero coefficient. Project each local factor onto the coordinate of that coefficient, then rescale at one site. This gives a restriction to a nonzero simple tensor, so monotonicity gives φ(C) ≥ 1. Multiplicativity and monotonicity give

    φ(Y) φ(C) ≤ φ(X) φ(C).

Cancel the positive finite factor and take the logarithm with the same normalization on both sides. This proves the claim. For products of shared indices H equals w. No factorization of C across parties was needed. If the inequality fails in one admissible placement, the stated transformation is impossible. Passing this test does not establish a construction.

**What changes if there are k branches?** Suppose the exact target is a sum of k local images of the same X ⊗ C. It is a restriction of their direct sum, using a separate block at every site for each branch. Direct-sum additivity gives φ(Y) ≤ k φ(X) after cancellation. Hence

    H(Y) − H(X) ≤ Δ(S) log₂ k.

For n independent copies of the data, the left side scales by n. A fixed positive gap requires exponentially many such summands even if the exactly restored C depends on n. In the triangular example the price bound gives k ≥ 2^(n/3). An ordinary matrix flattening across the third party already gives the stronger k ≥ 2^n there, since the rank ratio is 2^n and the catalyst rank also cancels. The example illustrates the accounting. It cannot establish a research advantage over that simpler test.

**Limits.** A coherent sum of local linear images is a particular algebraic representation. Counting summands is different from counting runtime choices of an adaptive program. An output with merely the original catalyst marginal may retain correlations and need not factor. The exact argument does not automatically pass to the two-error theorem for arbitrary catalysts.

## 4. What actually transfers to the Lab

### Compass and observation

The clock check gives an exact finite comparison. Let x, y and z be independent uniform residues modulo 12. Observe A = x + z and B = z + ky. Ask for x. Each observation pair has 12 preimages for every k. Every choice of y fixes z and x, and x = A − B + ky. The number of possible answers is 12/gcd(k,12).

| k | Answers still possible | Extra information sufficient and necessary for zero error |
|---|---:|---|
| 0 | 1 | None |
| 6 | 2 | One bit, the parity of y |
| 1 | 12 | One of 12 messages, or four fixed-length bits |

The passive distribution of (A,B) is identical in every row. A device must learn the calibration or be given it before it can justify the remedy. The counting proof and the [formal parity check](Compass.lean) do not require abc or RH. The practical connection is to the Lab's [confidence counterexample](../../CAT_CAS/active/birth_of_a_compass/geometry_of_knowability/README.md) and [blind calibration experiments](../../CAT_CAS/active/birth_of_a_compass/blind_refinement/README.md).

### FormalGen and the Wall

[Holtz's Corollary 5.2](https://arxiv.org/pdf/2612.03144#page=6) runs from estimate A to RH. RH by itself cannot discharge that premise. [HoltzPoint.lean](../../FORMALGEN/formalgen/HoltzPoint.lean) checks finite values. The analytic estimate retains its assumed status.

A C-Wall 2 transfer needs a simulation lemma. It must specify the parties and the shared tensor, charge adaptive control and rereads, preserve the required output for every initial tape, and turn a workspace bound into an upper bound on price or branch count. A representation that puts the entire computation at one site makes the geometric test vacuous. A representation that expands every adaptive branch for free hides the very cost under study. The standard for a useful result is a bound stronger than direct rank or a cheaper certified decision on the same task. No such separation is established here.

### Physics

[The GR preprint](https://www.alphaxiv.org/abs/2612.arithmetic-tensor-geometry-general-relativity) offers a useful observer example. If compatible metrics differ by a positive constant factor c, the covariant Ricci tensor stays fixed and scalar curvature changes by 1/c. Their combination G = Ric − Rg/2 stays fixed. This gives an observable independent of the unresolved scale. The reconstruction assumes spatial families, calibration and other physical structure. It does not derive space from primes. RH fixes the real part of nontrivial zeta zeros. Their [spacing statistics](https://onlinelibrary.wiley.com/doi/10.1112/mtk.70127) are a separate question.

## 5. What Lean checked

The separate [B09 rebuild](../archived_lean_437.json) at Git revision `045eb11b3189731e2b9cf8b398cb3f7b95c06878` compiled all 273 archived Lean files on 4.37.1. Its 2,412 named axiom reports check the Lab’s archived certificates. The external proof check below has its own inputs and receipt.

### External proof replay

I rebuilt the **649 project modules** required by the two theorem files from Sernau’s [pinned edition](https://github.com/lsernau/abc-lean/tree/6b1a33c1a32933e35fb9584b09ac00f74f4eea16) using Lean and Mathlib 4.37.1. Both theorem files are unchanged. The [compatibility edits](ports.json) affect 59 supporting modules. They include explicit homomorphism conversions, changes to simplification steps, prime instances for Witt vectors and elaboration limits. Mathlib and its libraries came from the pinned release cache. The compiler issued 148 warnings in 88 supporting modules. Of these, 134 concern deprecations. The rest concern simplification arguments and unused section variables.

| Question | Check |
|---|---|
| Does the abc constant work uniformly? | The locked statement chooses a positive real K after ε and before the coprime positive integers. The proof uses the explicit estimate, chooses n with 1/(n + 1) < ε, and raises the exponent on a radical at least one. The export also includes the ordinary, explicit, finiteness and signed integer theorems. |
| Does RH mean the usual zeta statement? | The locked proposition is definitionally equal to Mathlib’s RiemannHypothesis. It excludes the negative even integers and the pole. The conclusion is Re s = 1/2. |
| What about the extensions? | For Dirichlet characters the assertion concerns zeros in the open critical strip. For each number field the export covers the continuation, the strip theorem and an entire extension of (s − 1)ζ_K(s) whose zeros with positive real part lie on the critical line. This avoids interpreting the raw Dirichlet series outside its convergence domain. |
| Would an incorrect application pass? | Lean rejected the same abc application with exponent 1 − ε and the RH application with real part 1/3. The rejections test the statement bindings. They do not by themselves disprove alternate statements. |

FormalGen checked the compiler version, wrapper sources and axiom reports. The exported evidence contains all **16 named theorems**. The only axioms in the export were `Classical.choice`, `Quot.sound` and `propext`. The separate con-ron checker accepted **124,879 declarations** in verified mode. The [receipt](receipt.json) records the exact dependencies traced, control diagnostics, pins and stream digest. See the [replay guide](README.md).

The older 4.36.0 check exported four roots. This pass includes the extensions and more variants, so declaration counts across versions measure different sets. The replay checks the external mathematical arguments through a second implementation. It still relies on the correspondence between the formal statements and the intended mathematics, the exporter and the checker. It establishes neither an independent mathematical discovery nor a reduction to the Lab's catalytic machine. The tensor deductions above remain separate mathematical arguments.
