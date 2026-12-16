# Research Horizon 2026: Catalytic Complexity, Algebraic Obstructions, and Local-to-Global Testing

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: broaden the 2025-2026 catalytic and algebraic research horizon around C-Wall 3 / I6 global gluing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: abstract/intro-level literature scan and next-experiment map only; no new experiment run
Date: 2026-12-16

## 0. Scope and standing

This memo records a broadened abstract/intro-level scan of 2025-2026 catalytic
computing plus adjacent algebraic, coding, matroid, and proof-complexity
literature useful for the `I1..I5 -> I6` global-gluing gap documented in
`I6_GLUING_STRIKE.md` and `i6_gluing_results.json`. No experiment is claimed
here; no wall status changes; all walls remain `OPEN`.

Current local anchor from `I6_GLUING_STRIKE.md`: frozen census `s=10` 32/32 SAT
versus `s=11` 9/64 SAT and 55/64 UNSAT; every `s=11` UNSAT tuple passes local
I1..I5. Train-selected Hamming-ball radius motif R*=4 gets 27/28 held-out UNSAT
with 0 false kills; the human-supplied homogeneous degree-4 gluing template
matches all 99 checked labels. The next question is how to turn this finite
motif observation into structural theory and wall-relevant algorithms.

## 1. Strategic takeaway

The 2026 catalytic-computing frontier is no longer mainly about proving that
catalytic space is powerful. Recent work collapses nondeterministic/randomized
catalytic classes, characterizes lossy/robust variants, and moves to explicit
resource tradeoffs: sublinear catalytic space with polynomial time, Tree
Evaluation via matching-vector families and decoders, fast catalytic algorithms
for sorting/DFT/matrix multiplication/threshold circuits, and matroid/matching
problems in catalytic logspace. For C-Wall 3 this means:

- General catalytic class separations are crowded and collapsing; a sharper
  target is a quantitative tradeoff or a structural decoder/obstruction in a
  concrete circuit/TreeEval/linear-readout model.
- Our homogeneous degree-m gluing obstruction has a natural algebraic home in
  characteristic-2 determinantal sieving, exterior algebra, and linear
  delta-matroid/matroid parity algorithms.
- Our local-I1-I5 failure versus global I6 is an instance of the same
  local-to-global phenomenon studied by lifted/affine-invariant locally
  testable code theory and Tseitin proof complexity.

## 2. Catalytic computing and space-time frontier (2025-2026)

- **Catalytic Tree Evaluation From Matching Vectors**, Henzinger, Pyne,
  Ragavan, arXiv:2602.14320 / ECCC TR26-022 (v3 Nov 2026).
  TreeEval in `O(log n)` free space, polynomial time, and subpolynomial
  `2^{O(log^eps n)}` catalytic space. Framework reduces TreeEval to
  matching-vector families plus **decoders** (resembling decoding polynomials):
  vector dimension controls catalytic space; decoder sparsity controls free
  space and runtime. Direct lead: test whether our homogeneous/D=4 dual cores
  are decoders or generate matching-vector objects, and whether new decoders
  plug into their TreeEval framework.

- **Computing faster with a full memory: Catalytic algorithms break
  time-space lower bounds**, Orozco, Sheffield, Williams, arXiv:2610.24377.
  Unconditional catalytic speedups with `O(log n)` free and `poly(n)` catalytic
  space: sorting and DFT in `n^{1+o(1)}`, matrix multiplication in
  `n^{omega+o(1)}`, low-depth threshold circuit evaluation in
  `~O(|C| 2^d)` instead of `~O(|C| 4^df)`. Gives concrete catalytic targets
  where linear algebra/ANF-style readouts matter.

- **Frontier Space-Time Algorithms Using Only Full Memory**, Chmel, Dudeja,
  Koucky, Mertz, Rajgopal, arXiv:2602.21089 / CCC 2026.
  Polynomial-time `O(log n)` workspace with sublinear catalytic space matching
  non-catalytic time-space frontiers for directed st-connectivity, edit
  distance, LCS, and Frechet distance. Highlights that the meaningful frontier
  is sublinear catalytic space, not just `poly(n)` catalytic tape.

- **Catalytic space-efficient algorithms for Distance and Determinant**,
  Chakraborty, Datta, Shandilya, arXiv:2610.41723.
  Extends sublinear catalytic logspace to weighted shortest distance and
  obtains near-linear catalytic space for determinant; relevant because kernel,
  gauge, and rank tests are linear-algebraic.

- **Linear Matroid Intersection is in Catalytic Logspace**, Agarwala,
  Alekseev, Vinciguerra, arXiv:2509.06435 / ITCS 2026; **Maximum Matching and
  Related Problems in Catalytic Logspace**, Chakraborty, Datta, Kusre,
  Mukhopadhyay, arXiv:2604.24275 / ECCC TR26-080; **Bipartite Matching is in
  Catalytic Logspace**, Agarwala, Mertz, FOCS 2025.
  Matroid/matching optimization in `CLP`. Our kernel `K` is a binary linear
  matroid and I5 checks are small-circuit exclusions; candidate path to a CLP
  implementation or a matroid-intersection/delta-matroid formulation of I6.

- **Collapsing Catalytic Classes**, Koucky, Mertz, Pyne, Sami,
  arXiv:2504.08444 / FOCS 2025: `CL = CNL = CPrL`; compress-or-compute
  framework. **The Structure of Catalytic Space: Capturing Randomness and
  Time via Compression**, STOC 2025: unconditional `CBPL = CL`; time and space
  bounds separate iff achievable simultaneously in polytime CL.
  **Understanding Robust Catalytic Computing**, Koucky, Mertz, Sami,
  arXiv:2605.09648 / ITCS 2027: randomized/bounded-expectation-error models
  characterized. **Fully Characterizing Lossy Catalytic Computation**,
  Folkertsma, Mertz, Speelman, Tupker, arXiv:2409.05046 / Algorithmica 2026:
  `LCSPACE[s,c,e] = CSPACE[Theta(s + e log c), Theta(c)]`.
  Implication: nondeterminism/randomness no longer provide easy separation
  axes; error-robustness has explicit cost `e log c`.

- **Quantum Catalytic Space**, Buhrman, Folkertsma, Mertz, Speelman,
  Strelchuk, Subramanian, Tupker, arXiv:2506.16324: quantum catalytic
  logspace, `TC^1 subset QCL`, `CL subset DQC_1`, open quantum subroutines.
  **Catalytic Communication**, Pyne et al., ITCS 2025 / ECCC TR24-188:
  catalytic communication complexity, one-free-bit three-round model tied to
  `F_2` rank, tight connections to non-uniform catalytic computation.
  **Streaming with Catalytic Memory**, Kaplan, Kaplan, Kaplan,
  arXiv:2607.09475 / ESA 2026: frequency moments/polynomials with logarithmic
  ordinary and polynomial catalytic memory; one-pass catalytic memory offers no
  gain, multipass lower bounds.

- **Unconditional Separation Between LL and CLL**, Bhardwaj,
  arXiv:2610.15554 / FSTTCS 2026: unary `POW2` is in `CLL \ LL`; lower bound
  uses Hartmanis-Berman regular-sublanguage theorem. Shows a rare route to
  unconditional separations via rigid unary input families.

- **Catalytic Computing and Register Programs Beyond Log-Depth**, MFCS 2025:
  `SAC^2 subset CSPACE(O(log^2 n / loglog n), 2^{O(log^{1+eps} n)})`, register
  programs for polynomial evaluation/matrix powering. **Improved Bounds on the
  Space Complexity of Circuit Evaluation**, Shalunov, CCC 2026: direct
  circuit-to-TreeEval reduction with `O(sqrt(s log s))` space. **On the
  Cook-Mertz Tree Evaluation procedure**, Goldreich, ECCC TR24-109 and
  Springer 2025: presentation of the Cook-Mertz one-level gadget.

- **Quarantine:** ECCC TR26-044, "Polynomial-Time Almost Log-Space Tree
  Evaluation by Catalytic Pebbling" (Asadi, Cleve), was **withdrawn on
  2026-04-07** because of an error in the polynomial degree calculation.
  Do not use or cite its claimed bound.

## 3. Algebraic, coding, and proof-complexity leads for I6

### 3.1 Determinantal sieving, exterior algebra, linear delta-matroids

- **Determinantal Sieving**, Eiben, Koana, Wahlstrom,
  arXiv:2304.02091 / TheoretiCS 2025. In characteristic 2, `2^k` evaluations
  sieve polynomial monomials whose odd support spans or bases a linear matroid;
  over general fields uses exterior algebra. Our homogeneous D=m system has
  equation coefficients `det(A_j[S,L])` (matroid basis indicators), so this is
  a direct algorithmic language for expressing or simplifying I6.
  Hypothesis: the homogeneous D=4 inconsistency is equivalent to a
  determinant/Pfaffian/odd-support sieving condition or a small set of such
  conditions; test against A11, pure-I6, `s11_053`, B_4*, W_{4,11}, and all 96
  census tuples.

- **Faster Algorithms on Linear Delta-Matroids**, Koana, Wahlstrom,
  arXiv:2402.11596 / STACS 2025; **FPT Algorithms over Linear Delta-Matroids
  with Applications**, arXiv:2502.13654 / ESA 2026. Linear delta-matroids are
  represented by principal submatrices of skew-symmetric matrices and capture
  matching/parity structures. Our support-4 paired kernel words (`a,a,b,b`) and
  C2 pair circuits suggest checking whether I6 is a linear delta-matroid parity,
  intersection, or coverage condition rather than an ordinary matroid rank
  condition.

### 3.2 Lifted codes, affine invariance, local-to-global agreement

- **Absolutely Sound Testing of Lifted Codes**, Haramaty, Ron-Zewi, Sudan,
  Theory of Computing 2015; **New affine-invariant codes from lifting**, Guo,
  Kopparty, Sudan, ITCS 2013; **From Local to Robust Testing via Agreement
  Testing**, Dinur, Harsha, Kaufman, Ron-Zewi, ITCS 2019; **Lower Bounds for
  Constant Query Affine-Invariant LCCs and LTCs**, Bhattacharyya, Gopi,
  CCC 2016; **Limitations on Testable Affine-Invariant Codes in the High-Rate
  Regime**, Guruswami, Sudan, Velingker, Wang, ECCC TR14-067.
  Lifted codes consist exactly of words whose restrictions to every small
  affine subspace satisfy a base code; our I1..I5 local checks on kernel words
  are analogous, while I6 is a global agreement/gluing failure. Leads:
  formulate I1..I5 as a lifted local test, use agreement-testing transformations
  to define robust global tests, and use higher-order Fourier/Gowers arguments
  to prove degree/locality lower bounds.

### 3.3 Tseitin parity/proof complexity and linear LDC context

- **Tight Bounds for Tseitin Formulas**, Itsykson, Riazanov, Smirnov, SAT 2022;
  **Characterizing Tseitin-Formulas with Short Regular Resolution
  Refutations**, de Colnet, Mengel, JAIR 2023; **Resolution Is Automatable on
  Tseitin Formulas**, Itsykson, Smirnov, ECCC TR26-332 (Nov 2026). Tseitin
  parity contradictions are global even-cover obstructions whose proof
  complexity is governed by treewidth/cutwidth; test whether a graph/hypergraph
  built from a tuple has a width parameter controlling I6 proof/core size, and
  whether Tseitin-style width techniques can yield a lower bound theorem.

- Current C-Wall 3 linear-LDC context: **Reed-Muller Codes are Optimal Binary
  Linear 3-Query LCCs**, arXiv:2611.03145; **Exponential Lower Bounds for
  2-query Relaxed Locally Decodable Codes**, arXiv:2602.20278 / STOC 2026;
  **Nearly Tight Lower Bounds for Relaxed Locally Decodable Codes**,
  arXiv:2511.21659. Useful for aligning the finite peeled readout model with
  the asymptotic linear-LDC/obliviousness side of C-Wall 3.

## 4. Ranked concrete next experiments

1. **Recode I6 via determinantal sieving / linear delta-matroid parity.**
   Express the homogeneous D=4 inconsistency as a determinant, Pfaffian, or
   delta-matroid condition; compare against exact labels on all 96 census
   tuples plus anchors. Success criterion: one structural condition reproduces
   all labels (including `s11_053`) with a proof of equivalence or a clean
   counterexample.
2. **Bridge to HPR26 matching-vector decoders.**
   Read the decoder definition in arXiv:2602.14320 and check whether minimized
   homogeneous/D=4 dual cores are decoders or yield a matching-vector family;
   test whether decoder sparsity maps to our core sizes.
3. **Turn I1..I5 into a lifted local test.**
   Use lifted-code agreement testing/Gowers uniformity to try to prove a
   general `s`-threshold or a lower bound showing no finite local invariant of
   bounded support suffices. This would upgrade the finite s=10/11 census to a
   theorem.
4. **Treewidth/proof-width connection.**
   Construct a hypergraph/incidence graph per tuple; compare minimal dual-core
   size with treewidth/cutwidth. If correlated, apply Tseitin width lower-bound
   machinery to prove hardness of global gluing.
5. **Catalytic-space implementation or target.**
   Use new matroid/matching-in-CLP results to test whether the canonical
   kernel/motif verifier can run in catalytic logspace, or use OSW26/HPR26
   targets to define a quantitative clean/catalytic/time tradeoff for the
   readout/ANF circuit.

## 5. Limits

Abstract/intro-level scan only; not a full-paper audit. Concrete claims should
be checked against the cited PDFs before being used as theorem dependencies.
No new experiment was run for this memo; no wall status or claim level changed;
all walls remain `OPEN`. In particular, determinantal sieving/delta-matroid
connections and decoder analogies are hypotheses to test, not established
results.
