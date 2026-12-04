# The Gemini 4 Neon consultation

**Command:** `agy --model gemini-4-neon-xhigh --effort xhigh --print=<prompt>`
**Model:** `gemini-4-neon-xhigh` (extra high)
**Effort:** `xhigh`
**Date:** 2026-12-03
**Status:** the long tool-enabled prompt returned a backend 404; the short tool-free prompt
succeeded. The response below is verbatim.

## The ask

The lab asked for a blind spot in the 50.14 hill-climb: a public, arithmetic-coupled
re-encoding that reaches the quadrature in polynomial shots, or a representation/access
argument that the dihedral fold is bedrock. The model was told not to repeat E199/E200,
E212-E214, or the RSB slices, and to be adversarial.

## The response

```text
**Verdict and Representation/Access Argument**

No classical re-encoding of 50.14 yields a poly(log N) order route. Two stacked walls block it. First, the dihedral fold is algebraic bedrock for any lift of the even table: functions of cos(2*pi*k*d/N) remain in the Z_2-invariant subalgebra (d <-> N-d), where sin(2*pi*k*d/N) is orthogonal and absent. Second, breaking parity before projection so a public substrate emits exp(2*pi*i*k*(a^x mod N)/N) still hits the access wall. Evaluating M=poly(log N) points without coherent 2^n-state entanglement and collapse onto one periodic fiber {x_0+j*r} spreads pseudorandom spectral weight across r modes at O(1/sqrt(r)) by Parseval against O(1/sqrt(M)) shot noise (SNR O(sqrt(M/r))), with birthday collisions O(M^2/r). Only quantum fiber collapse (or non-generic sieves like GNFS at L_N[1/3]) escapes.

**1. Regev/Ragavan-Vaikuntanathan Multi-Base QPE + Classical BKZ**

Mechanism: Re-encode a^x mod N into prod_{i=1}^d b_i^(x_i) mod N (d ~ sqrt(n)), mapping order-finding onto a d-dimensional period lattice. A Gaussian superposition over small exponents passes through QFT to sample dual vectors with full quantum quadrature, while classical LLL/BKZ recovers factors across O(sqrt(n)) shots. Fibonacci arithmetic cuts depth to O(n^(3/2)) and space to O(n) logical qubits. Adversarially, it abandons classical hardware, still needs thousands of fault-tolerant qubits for RSA-2048, and relies on an unproved lattice heuristic.
Experiment: Inputs: 16-24 bit semiprimes N, d=ceil(sqrt(n)) small primes, d+4 noisy shots. Measurement: dual residual, recovery rate, depth ratio vs 1D QPE. Null: uniform dual vectors into BKZ.
Expected outcome: O(sqrt(n)) depth drop and high noiseless recovery, failing under physical noise without QEC.
Falsifier: Exact dual samples fail BKZ at O(d) shots, or overheads erase depth gains at n=2048.
Hardware dependency: Simulator or 39-45 qubit QPU (bench); O(n) fault-tolerant logical qubits (RSA-2048).

**2. Pre-Fold Asymmetric Character Re-Encoding (Classical Control)**

Mechanism: Break d <-> N-d before projection by mapping random public exponents x_j in [0,N-1] via y_j=a^(x_j) mod N into Kloosterman phase z_j=exp(2*pi*i*(k*y_j+c*y_j^(-1))/N) for coprime k, c. Unlike E199/E200 lifts, this populates quadrature directly, decoupling parity from access. Adversarially, local parity repair adds zero period gain: unentangled samples remain stuck at O(sqrt(M/r)) SNR.
Experiment: Inputs: 24-44 bit semiprimes N, coprime a, M=(log2 N)^3 random x_j. Measurement: Var(Im(z_j)) and offline matched-filter SNR at 1/r. Null: random permutation on Z_N^* at identical x_j.
Expected outcome: Var(Im) ~ 0.5, while 1/r SNR matches null within O(1/sqrt(M)) once r > M^2.
Falsifier: >5 sigma excess SNR at 1/r over null at M=poly(log N) across 24-44 bits.
Hardware dependency: Commodity CPU/GPU.

**3. DQC1 One-Clean-Qubit Phase-Twisted Trace**

Mechanism: Test whether 1-qubit coherence reaches arithmetic quadrature without full entanglement. Apply controlled W_k=D*U_a^k to one pure qubit and n maximally mixed qubits, with U_a^k|y>=|a^k*y mod N> and D|y>=exp(i*pi*y/N)|y> for y<N (identity for y>=N). Control <Y> estimates Im(Tr(W_k))/2^n=cot(pi/(2g))/2^n where g=gcd(a^k-1,N): zero at g=1, O(g/2^n) at g>1. Adversarially, factor g=p ~ 2^(n/2) gives O(2^(-n/2)) bias only on sparse 1/r_p multiples of unknown r_p, forcing exponential shots.
Experiment: Inputs: 12-20 bit semiprimes N, k over oracle r_p-multiples and random values, S=(log2 N)^4 shots/k. Measurement: <Y> bias vs n and random-k hit rate. Null: random bijection on Z_N with identical D.
Expected outcome: At known r_p-multiples, <Y> vanishes into 1/sqrt(S) noise by n=16; random k matches null.
Falsifier: Unassisted k-sampling keeps <Y> bias above 2^(-n/4) and recovers r in poly(n) shots.
Hardware dependency: Simulator to n=14; n+1 noisy qubits (1 clean) for bench.
```

## The action

E218 tested idea 2, the Kloosterman pre-fold phase. The channel is live at small N when `M>r`
(5 of 6 cases, `z` 3.61 to 9.87, `p<=0.0015`) and null at 24-bit semiprimes with
`M=(log2 N)^3` (`z=-0.74` and `-1.27`, `p=0.746` and `0.915`). The phase is not even; the
quadrature is populated. The channel is the `O(r)` readout: the matched filter needs the true
`r` and `M>r` samples. The Neon representation/access argument is confirmed by the data.

Idea 1 (multi-base QPE + BKZ) is a quantum/lattice route that still needs the fault-tolerant
register at RSA-2048. Idea 3 (DQC1 one-clean-qubit trace) is a mixed-state quantum route whose
bias is `O(g/2^n)`; it is a candidate for the next small-N quantum simulation, not a classical
crossing.

## Next step

```text
carrier: software_orbit
geometry: the Kloosterman matched filter scanned over candidate orders; the peak at the true r; the scan cost O(N M)
tape-native loop: (N,a,M) -> z -> scan r' -> peak -> null
repro: python3 experiments/E219_kloosterman_blind.py (planned)
hardware dependency: none for the classical blind scan; the DQC1 and multi-base routes need the quantum register
```
