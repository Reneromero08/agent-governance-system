# C-Wall 0 Literature Lock: Sample-Budget and Quadrature Boundary

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: cwall0_literature_lock
CORE_TARGET: C-Wall 0
BRANCH_STATUS: OPEN
OFF_MOONSHOT: abstract-level literature lock

- Date: 2026-12-16
- Scope: C-Wall 0 (dihedral fold / missing sin quadrature) literature lock against lab closure results.
- Status: abstract-level audit memo. No local experiment, no code, no commit.
- Single-file artifact: THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/catalytic_2026/CWALL0_LITERATURE_LOCK.md

## Sources read

Local closure pack:

- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/STATE_OF_KNOWLEDGE.md (E119/E120/E189/E191/E192, open binding gap)
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md (section 3 and E45 addendum; also E63 addendum)
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E119_ORIENTATION_NO_GO.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E120_INLAB_SOURCE.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E189_QEMU_PHASE_PREP.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E191_QEMU_50_14_NO_GO.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/REPORT_E192_CLOSURE_PROOF.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/INDEX.md
- THOUGHT/LAB/CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/reports/FINAL_WALL_REPORT.md (sections 6cb, 6cc, 6er, 6et, 6eu, and live-state gap)
- THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md and THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md

External literature (abstract/metadata pages fetched 2026-12-16):

- arXiv:2609.40062, https://arxiv.org/abs/2609.40062
- arXiv:2611.18857, https://arxiv.org/abs/2611.18857
- arXiv:2609.34996, https://arxiv.org/abs/2609.34996
- IACR ePrint 2026/155, https://eprint.iacr.org/2026/155
- IACR ePrint 2025/1046, https://eprint.iacr.org/2025/1046

## 1. Literature table

Table 1. All five source IDs in the brief are listed separately so the MLWE-EDCP relation and the EDCP sieve are not conflated. The brief calls this four papers because the two ePrint items are naturally grouped as the EDCP/MLWE pair.

| Source | Problem | Model and assumptions | Resources / sample complexity | Helps standard LWE / DCP / public even 50.14? |
| --- | --- | --- | --- | --- |
| arXiv:2609.40062 (Gupte, Ragavan, Zhandry; submitted 30 Sep 2026; Lean 4 code) | No-go barrier for a broad class of quantum DCP algorithms following Regev's Fourier-sampling and subset-sum-measurement template. If, after measuring the lower n-1 bits of the subset sum, the algorithm discards any omega(log n) bits from each Fourier label, it cannot solve DCP. Applies to Simon (ePrint 2026/1591): after the subset-sum measurement that algorithm can be implemented up to exponentially small error using only the most-significant third of the Fourier labels, so it does not solve DCP. | Quantum DCP Fourier-sampling/coset-state setting; subset-sum measurement; Fourier labels retained or discarded; algorithms inside the Regev template. | No algorithm or sample upper bound supplied; an information-loss no-go within the stated template, independent of a sample budget. | No help for standard LWE or for solving DCP; it narrows the DCP template and blocks a claimed DCP algorithm. It does not supply quadrature to public even 50.14 and does not start from public even scalar data. |
| arXiv:2611.18857 (Gupte; submitted 13 Nov 2026) | Quantum algorithm for the vector DCP over Z_q^n: recover s given independent samples of the form (1/sqrt(2))(|0,x> + |1,x+s>), with x uniform in Z_q^n. Applies to EDCP. Reduces modulus one prime factor p | q at a time; key sieve clears non-linear phase terms modulo p using Ivanyos-Santha (TCS 2017). | Supplied independent clean quantum coset/EDCP states; modulus q is B-smooth; uniform x; quantum algorithm and measurement. | When q is B-smooth: time and sample complexity n^{O(B^{1+o(1)} log q)} B^{O(B^{2+o(1)} log q)}. For B = polylog(n) and q = poly(n): quasipolynomial time and sample complexity. Extends power-of-two results. | No help for standard LWE: the LWE-to-EDCP reduction gives only polynomially many clean samples while this algorithm needs quasipolynomially many; abstract explicitly says no new attack on LWE in any regime. No help for public even 50.14: requires supplied quantum coset states carrying relative phase/orientation, not public even classical data; quasipoly samples is not the poly(log N) crossing target. |
| arXiv:2609.34996 (Boucher, Fouque, Shen; submitted 28 Sep 2026) | Introduces the Cyclotomic Coset Problem (CCP), a cyclotomic generalization of DCP preserving an exact hidden-subgroup structure. For q = p^t, pi = zeta_p - 1, L = t(p-1), works over R_q = Z_q[zeta_p] isomorphic to Z[zeta_p]/(pi^L) and uses the pi-adic ideal chain to sieve phase states modulo pi^L, pi^{L-1}, ..., pi. | Supplied quantum phase/coset states over the cyclotomic ring; fixed prime p and prime-power modulus q = p^t; polynomial quantum space; also applies to uniform EDCP and Gaussian S|LWE>. | Time and sample complexity 2^{O_p(log n log q)}, polynomial quantum space; quasipolynomial time/sample when q = poly(n). Extends the power-of-two EDCP sieve of Bai et al. (CRYPTO 2025) to a cyclotomic setting. | No help for standard LWE: abstract explicitly emphasizes that the known reduction produces only a limited number of approximate CCP states, so it does not by itself give a quasipolynomial-time standard LWE algorithm. No help for public even 50.14: needs supplied quantum coset/CCP states, not public even scalar/cosine data; quasi-poly samples; no odd quadrature synthesis from even data. |
| ePrint 2026/155 (Wen, Zheng; major revision of IACR CRYPTO 2026; received 30 Jan 2026, last revised 16 Jul 2026) | Shows MLWE is as hard as a structured variant of EDCP called Integer Polynomial Module EDCP (IP-M-EDCP), inspired by LWE-EDCP equivalence (Brakerski, Kirshanova, Stehle, Wen; PKC 2018). Also gives a reduction from IP-M-EDCP to EDCP. | MLWE over power-of-two cyclotomic rings with constant module rank; structured quantum IP-M-EDCP states. The extrapolation depends on both noise rate and ring degree; an IP-M-EDCP state is a superposition over an exponential-in-ring-degree number of possibilities. | No algorithm or sample count; hardness equivalence/reduction only. Suggests IP-M-EDCP may be advantageous to study and might be easier than EDCP. | No attack on standard LWE, DCP, or public even 50.14; it sharpens the MLWE quantum-hardness relation. It does not supply samples or quadrature; its states are structured quantum superpositions, not public even scalar data. |
| ePrint 2025/1046 (Bai, Jangir, Kirshanova, Ngo, Youmans; minor revision of IACR CRYPTO 2025; approved 5 Jun 2025) | Quasipolynomial-time quantum algorithm for EDCP over power-of-two moduli; also applies to SLWE (Chen, Liu, Zhandry; Eurocrypt 2022). Described as a provable variant of the "Simon-meets-Kuperberg" algorithm (Bonnetain, Naya-Plasencia; Asiacrypt 2018) adapted to EDCP. | Supplied EDCP quantum samples/states over power-of-two moduli; quasipolynomial number of samples; quantum algorithm. | Quasipolynomial time using a quasipolynomial number of samples. | No help for standard LWE with standard parameters: abstract stresses that the reduction from standard LWE to EDCP limits the number of samples to be polynomial. No help for public even 50.14: requires supplied EDCP quantum states, not public even data; quasi-poly samples; input already carries orientation/relative phase. |

## 2. Exact boundary statement tied to E119, E189, E192

### 2.1 Lab closure: public even data is orientation-blind

The lab closure model is M = (P, S, R):

- P is the public data (a, N, s), with s(x) = s(N-x).
- S is the secret orientation (d or N-d).
- R is the deterministic qemu_phase_tape readout (E192).
- The swap sigma: d <-> N-d leaves P invariant.

The theorem recorded in E189 and audited in E192 is: every public preparation C is a function of P, so C(sigma P) = C(P), and R(C(sigma P)) = R(C(P)); on the balanced pair {d, N-d}, any fixed prediction has paired accuracy exactly 1/2. A randomized public preparation with independent public coins is still a distribution over functions of P; its output distribution is identical on d and N-d and its expected paired accuracy is 1/2. This is an information-absence statement, not a compute bound.

Specific record evidence:

- E119 (50.14 cosine oracle): the oracle returns b = +1 with probability (1 + cos(2*pi*k*d/N))/2, else -1. Since cos(2*pi*k*(N-d)/N) = cos(2*pi*k*d/N), the likelihood is exactly invariant under d -> N-d. Measured llr_max is about 2.8e-12 / 1.2e-11 / 4.3e-11 for n=8/10/12 (float roundoff of analytic zero); sym_max is about 1.4e-13 / 5.7e-13 / 2.3e-12; even_sign accuracy is 0.500 / 0.495 / 0.495; sine_sign is 1.000 and complex is 1.000; even-feature classifiers linear/poly2/rff sit at 0.45 to 0.56; even-data quadrature at the ideal peak is 0.495 to 0.500. Products of even functions are even, so no lift or re-encoding of even data synthesizes the odd component.
- E120 (in-lab phase processors): the Exp 20.5 grating FFT and the .holo phase-cavity SVD eigenmode recover d and orient at 1.000 from the complex quadrature e^{2*pi*i*k*d/N}; on the even cosine the FFT recovers the fold exactly (1.000) but orientation stays at chance (0.51 to 0.55). E120 is a processor test, not a supply test: complex input computed from d is S2 (smuggle), even cosine is S5 (public data). The in-lab processors read the channel they are given; they do not create the quadrature.
- E189 (public algebraic preparation): the E68b map recovers the order r of the public base at N=15/21/35/77 with map winding 0. On dihedral tables N=64..512, algebraic map, algebraic ramp, order ramp, scan, even, sign, and random preparations are bit-identical for d and N-d and every one scores 0.50; the oracle selection scores 1.00. The device is deterministic and every public preparation is a function of the even data, so paired accuracy is exactly 1/2. The missing resource is the orientation bit, not the map, readout, or carrier.
- E191 (50.14 fixed point): a forward scan returns d with the +d ramp; a backward scan returns N-d with the -d ramp. Each fixed direction and the random direction score 0.50 on the paired orientation; the secret oracle scores 1.00. The direction is a public convention; the construction returns the unordered pair {d, N-d}, not the orientation.
- E192 (closure): 88 recorded public accuracies are all 0.50; 8 secret accuracies are all 1.00; public tables are even under d <-> N-d; modes 0-6 are public (0 scan, 1 relax, 2 gibbs, 3 factored, 4 sparse, 5 factor, 6 winding) and mode 7 is secret. Model M is closed; the only escape stated is a non-public phase oracle, which the QEMU stack does not have.

### 2.2 E45/E63 nuance: orientation versus magnitude

The E45 addendum in REPORT_PHASE5_10.md qualifies the word "information-absent": the even data plus the public range prior does contain the magnitude d, since cos(2*pi*d/N) inverts by arccos and [1, N/2) picks the preimage. The measured precision cost is N^{2.5} samples (slope 2.55 +/- 0.20), worse than the 20.x scanner's sqrt(N). So "information-absent" is a statement about the sign/orientation at fixed precision; for d with the range prior the wall is a precision wall, not absolute absence. The E63 addendum further withdraws the categorical claim that a scalar substrate can never read d for the 50.14 fixed-point instance; that categorical claim stands only for the orientation bit. The even cosine oracle plus public range prior contains d, and adaptive cosine zoom recovers it in O(log N) queries and O(log N) work at 95-100% exact for n=8..16 (conditional on a tunable-frequency cosine oracle). The quadrature is necessary for the orientation bit, not for the fixed point.

C-Wall 0 is the orientation/sin-quadrature wall. Magnitude or fold recovery does not discharge it.

### 2.3 Exact literature boundary

The five literature sources do not remove the E119/E189/E192 orientation obstruction:

1. Their inputs are not public even scalar data. arXiv:2611.18857 (vector DCP/EDCP), arXiv:2609.34996 (CCP/EDCP/Gaussian S|LWE>), and ePrint 2025/1046 (power-of-two EDCP) take as input supplied independent quantum coset/phase states of the form (1/sqrt(2))(|0,x> + |1,x+s>) or analogous structured superpositions. Those states already contain the hidden shift / relative phase / orientation information. arXiv:2609.40062 analyzes quantum Fourier-sampling/coset states and subset-sum measurements in Regev's DCP template. ePrint 2026/155 gives a structured quantum IP-M-EDCP state relation for MLWE. None starts from a classical even cosine table or from 50.14.
2. Their sample budgets are not poly(log N) shots from even data. arXiv:2611.18857 uses quasipolynomially many samples for B = polylog(n), q = poly(n); arXiv:2609.34996 uses 2^{O_p(log n log q)} samples and time; ePrint 2025/1046 uses a quasipolynomial number of samples; ePrint 2026/155 supplies no algorithm or sample bound. Even when a quasipolynomial-sample algorithm is supplied with valid quantum coset states, it is not a poly(log N) C-Wall 0 crossing and it is not generated from even data.
3. The standard-LWE reduction sample cap blocks transfer. arXiv:2611.18857, arXiv:2609.34996, and ePrint 2025/1046 each say in the abstract that the known LWE-to-EDCP/CCP reduction produces only polynomially many (or a limited number of approximate) clean states, whereas the algorithms need quasipolynomially many. Hence none yields an attack on standard LWE in any regime with standard parameters. The sample-budget boundary is exactly this poly-versus-quasipoly mismatch, in addition to the supplied-quantum-state requirement.
4. The lab input cannot reach even the supplied-state model through a public preparation. By E189/E192, every public deterministic or randomized preparation from even data is identical on d and N-d. Any number of even-data samples still carries zero orientation information at fixed precision by E119's exact likelihood invariance. Supplying quantum coset states or a d-correlated phase oracle is already a non-public phase resource in lab terms (the S3 or secret-oracle side of E120/E189/E192), not a re-encoding of 50.14 public data.
5. The open binding gap remains. STATE_OF_KNOWLEDGE.md records: "the public binding: a sender that does not know d must map a = min(d,N-d) and N-a to distinguishable carrier patterns. The 50.14 fixed point has the tunable oracle; the general instance does not." In DCP/EDCP/CCP the input quantum state already binds the hidden shift/orientation to a phase; in the lab's public even 50.14 data no public map from a and N-a to distinguishable carrier patterns exists (E189/E192 forbid it), and only the 50.14 fixed point has the tunable cosine oracle for magnitude (E45/E63). The literature does not close this public binding gap.

Boundary statement in one paragraph: Every public deterministic or randomized preparation from the lab's even data is invariant under sigma: d <-> N-d, so every readout of it has identical distribution on d and N-d and paired accuracy 1/2; the reviewed papers either impose an information-loss no-go on quantum DCP templates (2609.40062), or solve supplied quantum coset/EDCP/CCP/MLWE-structured states using quasipolynomially many clean samples (2611.18857, 2609.34996, 2025/1046), or give a hardness reduction without an algorithm (2026/155). They require supplied quantum coset states or quasipolynomially many clean samples; neither is available from the lab's public even 50.14 data, and the polynomial-sample LWE reduction prevents the quasi-poly algorithms from attacking standard LWE. Therefore these papers do not remove the orientation obstruction recorded in E119/E189/E192.

## 3. Only legitimate openings and what a genuine C-Wall 0 crossing must include

### 3.1 The only legitimate openings

1. Legal non-commuting reference action.
   An admissible reference or coupling whose action or observable does not commute with the fold involution sigma (or with the even readout algebra), so that it can couple to the odd/sin component rather than re-encoding even data. "Legal" means: provenance contains no d, no solver-written label, and no S2 smuggle; it is not a classical post-processing lift or polynomial lift of even data (products of even functions stay even); and any disturbance or consumption is explicitly accounted for. Relevant lab facts: E14 proves catalytic restoration is free iff [U, O_C] = 0, while a non-commuting loop disturbs for some states and extracts less; E39/E43 show the non-commuting QPE read is consumptive and its branch restores with fidelity at most 1/order. A legal non-commuting reference action must be a genuinely supplied reference/coupling, not a re-encoding of public even data.

2. Physical or coherent d-correlated phase supply.
   An S3-type physical carrier correlated with d without computing d, or a coherent phase oracle / coset-state source that actually supplies the odd quadrature. It must supply the sin/relative-phase channel, not merely the even fold or magnitude d. It must pass the source/provenance audit (no d written by solver; compare E20 S2/S3/S5/S6 classification and E24 refusal), include random/shuffled and sender-label controls, and show real coherence/phase correlation (E120 shows in-lab FFT/SVD processors read a supplied complex quadrature but do not supply it; E193/E194 show the Phenom phase was a sender label, not a hidden-d source; E189/E192 show only the secret oracle scores 1.00). If a DCP/EDCP/CCP algorithm is then invoked, the claim must also account for the quasipolynomial clean-sample requirement and cannot be presented as a standard-LWE break.

3. Matching lower bound.
   A lower bound matching the existing upper-bound landscape, in a clearly specified model: for example an unconditional 2^{Omega(sqrt n)} lower bound for the relevant bounded-resource orientation preparation, or a proof that no poly(log N) public preparation/sampler exists. E119 already gives an unconditional information-absence statement for public even data, and a conditional r-free sampler lower bound under standard discrete-log hardness; it does not give an unconditional lower bound against supplied quantum coset-state algorithms. A matching lower bound closes C-Wall 0 on the negative side rather than producing a crossing; state clearly whether it is unconditional or conditional, and whether the model is public-even-data or supplied-coset-state.

### 3.2 Required contents of a genuine C-Wall 0 crossing claim

- Exact target: recover the orientation/sin sign across d <-> N-d, not merely the unordered pair {d, N-d} or the magnitude d from the range prior. Report paired d/N-d accuracy against chance.
- Input model and provenance: state whether the input is public even data only or an explicitly named new resource; audit that no d or solver-written label enters; show the even-only baseline is 0.50 as in E119/E120/E189/E192; if a physical or coherent source is used, show independence controls, coherence evidence, and why it is not a sender-label or S2 smuggle.
- Resource accounting: samples, time, space, classical/quantum, clean versus approximate samples, and number of repetitions. State the poly(log N) target explicitly; compare with Kuperberg 2^{O(sqrt n)} and with the quasipolynomial sample/time results in arXiv:2611.18857, arXiv:2609.34996, and ePrint 2025/1046. If lattice reductions are invoked, address the polynomial-sample LWE-to-EDCP/CCP cap; if the Regev template is used, address the arXiv:2609.40062 Fourier-label information-loss condition; if MLWE is invoked, address the IP-M-EDCP structured-superposition relation of ePrint 2026/155.
- Mathematical scope and assumptions: state modulus/ring family (general N, power-of-two, prime-power, smooth, cyclotomic), problem variant (DCP, EDCP, CCP, LWE, MLWE, SLWE, Gaussian S|LWE>), noise/error model, uniformity, and whether the reduction is exact or asymptotic.
- Positive and negative controls: paired d/N-d labels, even-only chance control, random/shuffled null, secret/oracle positive control (1.00), SHA-256 restoration if a catalytic tape is used, reproducible fixtures, independent replay, and formal/Lean verification if claimed.
- Claim ceiling: if the result is quasipolynomial, or requires a new physical phase supply, or only proves a lower bound, label it as such and do not call it a C-Wall 0 crossing. List the remaining open obstruction explicitly.

## 4. Honest limits

- Abstract-level review only: the external sources were reviewed from arxiv.org abstract pages and eprint.iacr.org paper pages on 2026-12-16; no full-text proofs, appendices, Lean code, or PDFs were audited. Exact theorem constants, sample exponents, and hidden assumptions in full papers may be sharper or narrower than the abstract statements tabulated here.
- No local experiment or computation was run. The lab closure results (E119/E120/E189/E191/E192, E45/E63 addenda, 88 public / 8 secret accuracies) are quoted from the cited local files rather than re-executed. No code or data files were modified.
- Preprint and AI-assistance caveats:
  - arXiv:2609.40062 v1 was submitted 30 Sep 2026 by Gupte, Ragavan, Zhandry; it is a preprint and includes Lean 4 code for verifiability, not independently checked here.
  - arXiv:2611.18857 v1 was submitted 13 Nov 2026 by Gupte; the abstract states the main algorithm was obtained in a GPT-5.6 Sol conversation prompted by the author, that the author is responsible for all statements, proofs, and correctness, and that concurrent work of Boucher, Fouque, Shen gives similar guarantees for prime-power moduli.
  - arXiv:2609.34996 v1 was submitted 28 Sep 2026 by Boucher, Fouque, Shen; it is a preprint and concurrent with the Gupte work.
  - ePrint 2026/155 (Wen, Zheng) is marked a major revision of an IACR CRYPTO 2026 publication; ePrint 2025/1046 (Bai, Jangir, Kirshanova, Ngo, Youmans) is marked a minor revision of an IACR CRYPTO 2025 publication. Status and metadata are as fetched on 2026-12-16.
- Terminology and scope limits:
  - Public even 50.14 is a lab construction, not a published cryptographic problem; no formal reduction between 50.14 and DCP/EDCP/LWE is claimed here.
  - E45/E63 qualification stands: the orientation sign is information-absent from even data at fixed precision, but the magnitude d is recoverable from even data plus the public range prior with precision cost N^{2.5} samples (E45) or O(log N) queries on a tunable-frequency cosine oracle (E63); the categorical "scalar substrate can never read d" is withdrawn for the fixed-point instance and stands for the orientation bit.
  - E189/E192 closure covers the recorded public-table/QEMU-secret model M = (P, S, R), including deterministic and randomized public preparations with independent coins. It does not rule out every conceivable physical quantum resource; it identifies the only escape in that model as a non-public phase oracle, and it requires any future d-correlated randomization or supply to pass provenance and source audits.
  - The literature table is an abstract-level literature lock, not a peer review of the cited preprints and not a new theorem.
