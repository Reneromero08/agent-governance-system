# Research Horizon 2026B: Delta-Matroid Obstructions, Matrix-Space Rank, and Catalytic Register Operators

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: second 2026 research scan after the m=4 plane separator and m=5 I7 2D witness
BRANCH_STATUS: OPEN
OFF_MOONSHOT: abstract/intro-level literature scan and next-experiment map only; no new experiment run
Date: 2026-12-16

## 0. Scope and standing

This memo records a targeted 2026 literature scan after the results in
`ALGEBRAIC_PLANE_PROBE.md` (compact 2D slot-pair parity separator for the
157 m=4 plane orbits) and `i7_dimension_strike/REPORT.md` (inclusion-minimal
2D homogeneous-D5 witness K* inside I7). It is a follow-up to
`RESEARCH_HORIZON_2026.md` and does not replace it.

No new experiment was run for this memo. No wall status or claim level
changed. All hypotheses below are untested leads; all walls remain `OPEN`.

## 1. Strategic takeaway

Three facts from the completed strike sharpen the search:

- The m=4 plane word has **5 slots**; the m=5 word has **6 slots**.
- In m=4, five familiar invariants (slot-rank, minor, determinantal sieve,
  Pfaffian Klein quadratic, coarse linear delta-matroid) overlapped SAT
  classes, while a three-bit slot-pair parity condition separated all 21
  excluded orbit classes from all 136 SAT orbit classes.
- In m=5, I7 has a verified 2D homogeneous-D5 obstruction K*, and fresh
  deterministic dense draws were 8/8 UNSAT while sparse draws were 3 SAT / 3
  UNSAT.

The most useful new literature is therefore:

1. Structural delta-matroid theory where the **5-vs-6 element threshold** is
   sharp, plus a **Fano-plane circuit-parity framework** for binary
   delta-matroids.
2. Delta-matroid sieving and contraction-representation algorithms that
   operate over small rank.
3. New deterministic / matrix-multiplication-time linear matroid parity
   algorithms and Pfaffian pencils.
4. Matrix-space rank / shrunk-subspace algorithms and bounded-rank matrix
   space classifications.
5. Derivation/operator lower bounds for passive catalytic register programs.
6. Online-erasure testers for lifted affine-invariant codes.

## 2. Delta-matroids, binary delta-matroids, and parity

### 2.1 Smallest non-representable delta-matroids

- **Steven Noble and Seymour Williams, "The smallest non-representable
  delta-matroids", arXiv:2612.05637 (3 Dec 2026).**
  Every even delta-matroid on at most five elements is representable over some
  field by a skew-symmetric matrix. At six elements there are exactly two
  equivalence classes of even delta-matroids not representable by any
  skew-symmetric matrix over any field (and six four-element delta-matroids
  not representable by any symmetric matrix).

Lead: the m=4 five-slot Pfaffian/delta-matroid calculations in
`algebraic_plane_probe.py` live at ground-set size 5, below the first
skew-nonrepresentable even delta-matroid. The m=5 six-slot objects reach
ground-set size 6. Construct the combinatorial slot-feasibility delta-matroid
of a six-slot word/plane and test whether any excluded planes or I7 K* match
the two exceptional six-element classes. Note: the 5x5 or 6x6 alternating Gram
matrix D_ij = B(p_i,p_j) is already a skew representation, so the nontrivial
test is whether a separately defined combinatorial slot feasibility family is
non-skew-representable.

### 2.2 Fano framework for binary delta-matroids

- **Zhuo Li, Xian'an Jin, and Qi Yan, "A Fano framework for binary
  delta-matroids", arXiv:2609.08588 (8 Sep 2026).**
  For a binary delta-matroid D and transversal triple, seven natural
  properties (evenness, bipartiteness, global vertex-flip transforms, and
  Z_3-bipartiteness) are circuit-parity conditions on p_1,p_2,p_3 in F_2 and
  form the nonzero vectors of a subspace of F_2^3. The paper also gives a
  vf-safe counterexample showing binary representability is needed.

Lead: our compact condition produces a three-bit parity vector per plane
(excluded classes have sorted triples (0,0,1) or (0,1,1); SAT classes have
(0,0,0) or (1,1,1)). Construct the associated binary delta-matroid / tight
3-matroid for each plane and map this triple to its Fano circuit-parity
subspace. Check whether the 21 excluded planes are exactly those where a
specific functional or Fano point fails.

### 2.3 Delta-matroid sieving and linear delta-matroids

- **Tomohiro Koana and Magnus Wahlstrom, "FPT algorithms over linear
  delta-matroids with applications", arXiv:2502.13654 / ESA 2026.**
  Extends determinantal sieving to delta-matroid sieving: in O*(2^r) over
  characteristic 2 (parameterized by rank r), sieve a polynomial for a
  monomial whose support is feasible in a linear delta-matroid. Gives
  q-delta-matroid intersection/parity, set packing, and
  Delta-matroid Triangle Cover results.
- **Tomohiro Koana and Magnus Wahlstrom, "Faster algorithms on linear
  delta-matroids", arXiv:2402.11596 / STACS 2025.**
  Contraction representation over a skew-symmetric matrix; union and
  delta-sum representations in randomized O(n^omega); projected linear
  delta-matroid parity/coverage reduces to matrix rank; maximum-cardinality
  delta-matroid intersection in O(n^(omega+1)). Weighted linear
  delta-matroid parity remains open.

Lead: use the delta-matroid sieve directly on the small-rank slot/Pfaffian
structures and on the homogeneous coefficient system, instead of comparing
only coarse rank/degree summaries. Also test contraction/projection/twist
derived delta-matroids of the 21 excluded planes for a canonical separating
invariant.

### 2.4 Caution from 2026 delta-matroid counterexamples

- **Pengxiang Wang and Qi Yan, "Counterexamples to a conjecture of Bouchet on
  the diameter of even delta-matroids", arXiv:2612.16986 (10 Dec 2026).**
  Disproves the odd-component min-max identity even for binary delta-matroids:
  connected tight Eulerian 2-matroids can have zero odd-component bound and
  arbitrarily large covering deficiency.
- **Yan and Jin, "Twist Monomials of Binary Delta-matroids", Acta
  Mathematica Sinica 2026.**
  Characterizes normal binary delta-matroids with a single-term twist
  polynomial via intersection-graph components that are complete graphs of
  odd order or single looped vertices.

Lead / caution: do not assume matching-number or diameter heuristics explain
our slot parity condition in general; use these as structural tests and
negative controls for any proposed delta-matroid explanation.

## 3. Linear matroid parity and Pfaffian pencils

- **Kou Hamada and Satoru Iwata, "A Shortest Augmenting Path Algorithm for
  Linear Matroid Parity", arXiv:2610.03030 (Oct 2026).**
  First shortest augmenting path algorithm for linear matroid parity;
  deterministic O(n r^2 log r), or O(n r^2) with fast matrix multiplication,
  extending Gabow-Stallmann with Micali-Vazirani-style synchronized blossom
  formation. The conclusion explicitly identifies extending the shortest
  augmenting path framework to linear delta-matroid parity as a natural open
  direction.
- **Ryotaro Sato and Yutaro Yamaguchi, "Exact Matching in Matrix
  Multiplication Time", arXiv:2508.04081 (2026).**
  Uses the Pfaffian pencil Y(Z,L) = sum_l x_l (z_l1 wedge z_l2); coefficients
  [y^k] Pf Y decide exact-weight parity bases simultaneously for all k, with
  O(m r^(omega-1)) field operations; applies to exact linear matroid parity
  and Mader S-paths.

Leads: use the Pfaffian pencil to extract full parity-feasible profiles of
small slot-derived structures in near-matrix-multiplication time, and use
augmenting-path/blossom certificates to seek compact structural reasons for
K* minimality instead of enumerating 698k two-dimensional subspaces of I7.

## 4. Matrix spaces, symbolic rank, and shrunk subspaces

- **Foram Lakhani and Partha Mukhopadhyay, "Approximating commutative rank
  of matrix spaces in NC", ECCC TR26-185 (Sep/Oct 2026).**
  Deterministic NC^3 (1-epsilon)-approximation to the maximum rank of a matrix
  space over Q using 4-wise independent operators, operator scaling, and
  Schur-complement boosting; complements the recent NC noncommutative rank
  algorithm of Chatterjee, Ghosh, Gurjar, Raj, and Thierauf (ECCC TR26-100).
- **Yuni Iwamasa, "Blow-up size for the noncommutative rank of linear
  symbolic matrices with low-rank coefficients", arXiv:2611.31963v2
  (10 Dec 2026).**
  Shows the nc-rank is attained in a k-th blow-up once k is at least the
  maximum rank of the coefficient matrices; connects rank to shrunk-subspace
  certificates.
- **"On linear spaces of matrices of bounded rank", Selecta Mathematica
  (13 Mar 2026), and Clement de Seguins Pazzis, "Primitive spaces of matrices
  with upper-rank two over F_2".**
  Classifies bounded-rank-four matrix spaces and F2 primitive upper-rank-two
  spaces.

Lead: encode each plane or kernel word as a matrix space and compute
noncommutative rank, shrunk subspaces, and bounded-rank-locus certificates.
Check whether the 21 excluded planes or the minimal m=5 K* correspond to a
canonical rank-deficiency or bounded-rank class; the new NC algorithms make
this attractive for larger subspaces even though finite m=4/5 tests are small.

## 5. Catalytic register programs: operator/derivation formalism

- **Antoine Vinciguerra, "An Operator Approach to Register Programs for
  Catalytic Computing", arXiv:2609.18692 (16 Sep 2026).**
  Proves that every passive-output register program computing a polynomial of
  degree greater than three requires at least four input accesses,
  independently of the number of registers. Constructs register programs for
  x^(2t-1) with four input accesses and t registers for all t >= 2 and fields
  of characteristic 0 or > 2t-1. Represents a register program as a series of
  exponential derivation operators, reducing restoration to an operator
  identity. The paper includes an AI-use disclosure.

Lead: our homogeneous D=m system is a coefficient/Taylor/determinant expansion
of translated readouts. Recode it with derivations and exponential operators
to test whether the degree-4/5 threshold or the five-slot/two-word obstruction
corresponds to failure of a compact operator identity, and whether the
four-access lower bound explains model-level limitations. Treat as a
hypothesis, not an established transfer to our model.

## 6. Lifted codes and robust online testing

- **Esty Kelman, Uri Meir, and Kai Zhe Zheng, "Optimal Testing of Reed-Muller
  Codes with an Online Adversary", CCC 2026 / arXiv:2605.22813 (May 2026).**
  Defines semi-sample-based testers for Reed-Muller codes under online erasure,
  gives optimal soundness analysis, and extends the construction to lifted
  affine-invariant codes of Guo-Kopparty-Sudan, giving the first known testers
  for these codes in the online-erasure model.

Lead: if I1..I5 are recast as local restrictions of a lifted affine-invariant
code, semi-sample-based testers give a clean modern route to robust
local-to-global soundness statements for I6 rather than finite census scores.

## 7. Ranked next experiments

1. **Six-slot delta-matroid and Fano parity test.** On the 157 m=4 orbit
   planes and on m=5 I7/K*/fresh planes, build the combinatorial
   slot-feasibility delta-matroid and its Fano circuit-parity subspace; test
   matching to the Noble-Williams six-element exceptions and exact mapping of
   our compact pair-parity triple. Success: a structural theorem or a clean
   counterexample.
2. **Delta-matroid sieving separator.** Apply the Koana-Wahlstrom delta-matroid
   sieve and contraction representation to the homogeneous gluing polynomial
   and slot delta-matroids; test whether one compact sieve condition separates
   the 21 excluded from 136 SAT and explains K*.
3. **Pfaffian pencil parity profiles.** Use the Sato-Yamaguchi Pfaffian pencil
   to extract exact parity profiles and certificates for the 21 excluded
   planes and for K*; compare against the homogeneous-D4/D5 labels and the
   dense-vs-sparse fresh split.
4. **Matrix-space rank certificate.** For each plane/word form a canonical
   matrix space; compute nc-rank, shrunk subspace, and bounded-rank class;
   test correlation with excluded/SAT labels and K*.
5. **Derivation-operator recoding.** Translate the homogeneous D=m equations
   into Vinciguerra-style derivation/exponential operators; test for a compact
   operator obstruction and a degree-4/5 threshold explanation.
6. **Lifted-code robust tester.** Formalize I1..I5 as local lifted restrictions
   and attempt a semi-sample-based soundness statement for I6.

## 8. Limits

This is an abstract/intro-level literature scan, not a full-paper audit.
Citations and claims above are leads to verify against the primary papers
before use as theorem dependencies. No new experiment was run for this memo;
the proposed tests are hypotheses; no wall status or claim level changed; all
walls remain `OPEN`. In particular, the m=5 six-slot delta-matroid / Fano
parity connections and the catalytic derivation-operator transfer are untested
analogies, not results.
