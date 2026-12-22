# Five successive readings or 1,365 fixed ones

FRAME: readout
OFF-FRAME: normalized energy of coherent polynomial filters on the visible theta return
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error umbra_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can a measured value become necessary to construct a later distinction?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical oracle with relative readout after filtering, no physical amplification claim

Research-Gate: diagnostic pure theory after compass-counterfactual/068. No empirical comparison or learner promotion.

[Frozen targets](UMBRA_THEORY.md) · [Proof checker](umbra_proof.py) · [Lean lemmas](Umbra.lean) · [Theta energy](../automorphic_instruments/theta_return/ENERGY.md) · [Previous obstruction](draft.md)

**A discovery can specify the experiment that reveals the next discovery.** In a projected theta system, suppose a detector reports only a noisy ratio of energies. One occupied gain dominates the reading. Once we know its value, we can cancel its contribution before the next reading. The same rule works at arbitrary finite depth. At every step there are distinct possible inputs that all the earlier instruments together can fail to distinguish.

For one explicit alphabet, even two parallel measurements per round still need five rounds in the worst case. A completely preselected bank needs exactly 1,365 measurements. These count calls under a particular detector model. The energy range is extreme. I supplied the cancellation rule and a simple cold compiler exactly matches it. **Autonomous invention depth earned here is zero.** The contribution is a way to prove what information a new instrument can access.

## Interface and result

Let \(A\) be the visible block of the normalized odd sine reflection, and \(B=A^*A\). [The theta argument](../automorphic_instruments/theta_return/LAW.md) diagonalizes this squared return in the odd character basis. Work on the linear span. Allow unknown mixtures, repeated preparation and coherent polynomial control. This gives a different measurement from the paired wave relation, whose rank alone need not determine any attenuation.

Give the observer the sorted set \(\Lambda\subset[0,1]\) of \(N\) distinct possible eigenvalues. Let \(r\ge1\), \(N\ge r+2\). The input has unknown distinct occupied gains \(\lambda_0,\ldots,\lambda_r\) in descending order of **weight**, with squared weights proportional to \(1,e,\ldots,e^r\). The task is to identify that ordered tuple. Multiplicity and phase within each eigenspace are irrelevant. Define

\[
\Delta=\min_{x\ne y\in\Lambda}|x-y|,\qquad
t=\Delta/8,\qquad b=\Delta^r/(r+1),\qquad e=\Delta b^2/64 .
\]

Any smaller positive \(e\) works. In particular \(e/(1-e)<tb^2\). A request is any nonzero polynomial \(p\) of degree at most \(r\), with arbitrary real or complex coefficients. The apparatus applies \(p(B)\) before measuring. It returns only

\[
R(p)+\eta,\qquad
R(p)=\frac{\sum_i e^i |p(\lambda_i)|^2\lambda_i}{\sum_i e^i |p(\lambda_i)|^2},
\qquad |\eta|\le t .
\]

The denominator is positive since the support has \(r+1\) distinct points. No coordinates, absolute intensities or other side channels. Errors can be adversarial, including consistent repeated replies. We require deterministic worst-case recovery. Normalization is part of the instrument. Counting polynomials is different from counting individual applications of \(B\).

| Allowed controller | Guaranteed identification |
|---|---|
| One adaptive probe per round | At most \(r+1\) calls |
| Up to \(k\) parallel probes per round, \(N>kr+r-1\) | Exactly \(r+1\) rounds |
| One preselected batch, arbitrary decoding | Exactly \(\binom Nr\) calls |
| Even adaptive, degree at most \(r-1\) | Impossible in general |

## Why arbitrary competing filters cannot evade the bound

Scale each polynomial to maximum magnitude one on the alphabet. Call a gain quiet for it if \(|p(x)|<b\). A polynomial of degree \(d\le r\) has at most \(d\) quiet gains. Otherwise interpolate at \(d+1\) quiet points and evaluate at a point of maximum magnitude. Every Lagrange basis value has modulus at most \(\Delta^{-d}\), since each numerator factor is at most one and each denominator factor at least \(\Delta\). The triangle inequality gives a strict bound below \((d+1)b\Delta^{-d}\le1\), a contradiction. This includes arbitrarily precise near cancellation.

Fix any occupied prefix of length \(j\ge1\). If at least one of its gains is not quiet, its filtered mass \(D\) is at least \(e^{j-1} b^2\). The entire remaining mass \(U\) is at most \(e^j/(1-e)\). Appending any suffix changes the normalized average by at most \(U/(D+U)<t\). Consequently the ratio of the **prefix alone** is one valid answer for **every** completion. This common answer is the key to retaining old observations in the lower bounds.

## An access hierarchy with the entire record retained

After identifying \(j\) gains, submit

\[
p_j(z)=\prod_{i<j}(z-\lambda_i),\qquad p_0=1 .
\]

All preceding contributions vanish. The next occupied gain has magnitude at least \(\Delta^j\) under the filter, and the maximum on the alphabet is at most one. Its value therefore lies within \(t\) of the noiseless ratio. Even after error the nearest alphabet point is unique and correct, since \(2t<\Delta/2\). One more reading determines one more root.

Now retain the known \(j\) gains and every old reading. Every probe of degree below \(j\) has a nonquiet point among those gains. All such probes simultaneously admit replies independent of the remaining suffix. Choose these common replies for the old transcript, including any adaptive follow-ups. The old inferred gains remain correct. Two completions with different next gains still agree with all of it. The new degree-\(j\) probe separates them with disjoint allowed reply intervals. This is an existence statement about a hard transcript at each boundary. A single sequence of hard transcripts can also be nested by answering each learner query with the actual next gain. It remains a valid reply for all extensions of that prefix. Repeated earlier queries can keep their previous answers.

Removing the stored coefficients alone has no effect. Multiplying the recovered linear factors reproduces them. Restricting the coherent instrument to smaller degree genuinely removes access. If all degrees are available initially, the change is in knowing which experiment to issue. The resource separation below allows that stronger starting language throughout.

## Exact cost of a fixed bank

Choose any \(r\)-subset of the alphabet and put its elements first in any order. There are at least two possible last elements. Unless some query makes the whole subset quiet, every reply can be identical for both endings. Since a query can make at most \(r\) points quiet it can cover at most one such subset. All \(\binom Nr\) are necessary.

For sufficiency take one product of linear factors for every \(r\)-subset. The reply rounds to the earliest occupied gain outside that subset. Indeed its predecessors are zeros and it is nonquiet. Any two different tuples first disagree after some common prefix. Extend that prefix to an \(r\)-subset avoiding both disputed values, possible because \(N\ge r+2\). That query separates the tuples. All answers together identify the order uniquely.

## Why parallel probes still need feedback

Keep the set of all worlds consistent with every reply. At the start of round \(j+1\), keep all completions of one length-\(j\) prefix possible. The next \(k\) polynomials together make at most \(kr\) gains quiet in their union. For \(j<r\) and \(N>kr+r-1\), an unused gain outside the union exists. Append it. Reply to each query with the corresponding prefix average. Every suffix remains possible. If the same query was made earlier, its old common reply also works on the smaller pool. After \(r\) rounds at least two endings remain possible. This handles protocols that remember every byte and choose arbitrary coefficients using that history.

## A real spectrum, a severe caveat

For squarefree odd \(q\), the [squared gain](../automorphic_instruments/theta_return/ENERGY.md) of a character of conductor \(f\) is \(f/q\). For \(q=1155=3\cdot5\cdot7\cdot11\), every divisor \(f>1\) supports an odd primitive character. Use nontrivial local factors on its primes with odd total parity. At 3 only the odd nontrivial factor exists, and every larger prime permits either parity. The resulting alphabet has 15 gains with spacing \(2/1155\). The same construction works with more distinct odd primes. It permits arbitrarily long finite chains as the alphabet grows.

At \(r=4\), \(15>2\cdot4+4-1\). Five sequential calls suffice even though 1,365 preselected measurements are necessary. The published witness has gains \(1,1/11,1/3,1/35,1/5\) in that order. The constructive check restores each filter through a software .holo packet and forms the next one from the decoded prefix. The five filters have total degree ten. The full fixed bank has total degree 5,460 before sharing work. Shared powers can reduce that work greatly. The call bound assumes that every ratio still costs one readout.

**The weakest squared weight is about \(5.86\times10^{-113}\) times the strongest.** This is one sufficient choice and makes no practical sensitivity claim. With a fixed absolute error floor before normalization and probes capped at unit gain, the last mode adds at most \(e^r\) to each unnormalized sum. A floor that large admits the same prefix-only pair of answers for two different endings even after cancellation. Free amplification or increasing exposure must be costed in a physical proposal.

The opposite change also destroys the separation. With exact ratios, the unfiltered value alone determines the tuple. At the first differing position \(j\), the numerator difference has leading magnitude at least \(e^j\Delta\), while the tail has magnitude at most \(e^{j+1}/(1-e)\). All denominators are equal. This is why a generic assertion that feedback is necessary without specifying noise would be wrong.

## What the existing Compass could construct

As an additional proof check on the same disclosed example, the [Thimble](thimble.md) program constructs the coefficients before the checker compares them with the direct product. Given the first j gains, I supplied one constraint per gain a with entries 1, a, …, aʲ. Thimble applies its earlier learned elimination update. The first j columns become the identity by the Vandermonde determinant. Negating the final column and appending one gives the unique monic polynomial annihilating those gains. The coefficients pass through the catalytic carrier before the next ratio.

The checker discards the earlier installation and recomputes the same winning program from four published failed examples using the original search order. This illustrates transfer of an executable operation. The choice to cancel, the constraint rows, the nearest-gain decoder and the loop came from me. The direct product gives the identical coefficients even without the old training examples. No held-out learning experiment was performed.

## Verification and boundary

[Exact checker](umbra_proof.py) enumerates the possible local parities, checks every five-point interpolation denominator and every four-root filter for this alphabet, and verifies the disclosed example with exact fractions. [Lean](Umbra.lean) checks the rational sum bound, the perturbation of a normalized ratio, a nearest-point inequality and the adaptive adversary induction on the full surviving set. FormalGen also rejects a changed target. The spectral identification, interpolation argument, combinatorial counting and reduction to the hypotheses of those lemmas are on this page. No theorem establishes that a learner invented this policy.

A stronger research test must remove my product compiler from the learner, let it generate a program from primitive wave operations and check its causal effect on new systems. The direct product compiler is already call-optimal here. A claim of competitive savings in **that same call objective** has no headroom. A plausible next question is whether learning can reduce required exposure while preserving access under absolute noise. That would need a new instrument model, a fast analytic alternative and new data.
