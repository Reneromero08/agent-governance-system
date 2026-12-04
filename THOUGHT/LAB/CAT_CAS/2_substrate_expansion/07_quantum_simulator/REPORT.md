# REPORT — Universal Verification of the 07 Quantum Simulator

- **Branch:** `codex/catalytic-quantum-universal-verification`
- **Base:** `4866d1764`
- **Date:** 2026-11-28
- **Read first:** `CLAIM_LEDGER.md` classifies every result in this directory at
  `L0`-`L5` with its task class and roadmap status. This track has **zero flagship
  results and zero advances toward C5**. Do not cite a V-line number without the
  ledger.
- **Mode:** verification / evidence audit
- **Claim ceiling:** simulator correctness and measured scaling only. No `P = BQP` claim. No general BQP-simulation claim. No physical entropy-resource claim.
- **Preserved original:** `REPORT_15QUBIT_ORIGINAL.md` is the pre-existing experiment writeup, kept verbatim. Note that it documents a 15-qubit run while the checked-in `experiment.py` is configured for 25 qubits (`N_QUBITS = 25`, 512 MB state, 1 GB tape). That drift is itself part of the evidence audit below.
- **Second pass:** `REPORT_ADDENDUM.md` audits the tracks outside 07 that bear on the same claim — 17, 21, 24, 35, 49/50, and the conditional CET theorem. It credits the real Shor circuit and the rank-`r` compression, and documents the claims that do not survive. Read it with this report.
- **Third pass:** `REPORT_HOLOGRAPHIC_ADDENDUM.md` audits the holographic track — 20.11 `.holo` phase cavity, 49 decoder, 50.14 public fixed point, 50.5.6 polytope geometry, 33 MERA. It states the scaling law the chat asked for: `.holo` file constant, grating `M = 2^(bits/2+2)`, time `O(sqrt(N) log N)`, and the CTC route conditional on a substrate the repo has not built.
- **Fourth pass:** `REPORT_DIRECT_BOUNDARY.md` runs the decisive test proposed by the third pass — can the `.holo` eigenbasis be built without the grating? No. The eigenvector route factors only when `r_p < L/2 = 1024` (2/13 fresh instances, 0/10 above the Nyquist limit); every 42+ bit success in the repo is the full-grating autocorrelation fallback, which steps on exactly at `M > 2*r_p`. The public autocorrelation does not determine the boundary: Toeplitz overlap with the true covariance is at the random-subspace baseline (0.054–0.084 vs 0.0625). The 54-bit result is real, but it is an `Omega(sqrt(N))`-sample classical method, not a 32 KB boundary readout.
- **Fifth pass:** `REPORT_GAUSS_QUADRATURE.md` answers the two follow-up questions. `C(r_p)` is exactly a subgroup Gauss sum (verified to `7.5e-14`); it reduces to a Ramanujan sum in the primitive-root case, but the closed form needs `r_p`, so it is a verification identity, not a search algorithm. The general case is a Gauss period of index `(q-1)/r_q`. The measured hit rate is set by `max(|G_p|,|G_q|)` against the `1/sqrt(M)` noise floor: the hits clear it, the misses are near-total cancellation. The even-projection obstruction is a symmetry no-go: `d` and `N-d` give identical public data to `7e-14`, and correlating the real data with an odd reference at the true frequency is zero because the quadratures are orthogonal.
- **Sixth pass:** `REPORT_THREE_SUBSTRATES.md` operationalizes "non-linear time / reversible substrate" as three computable models and runs each on small instances. **A (CTC fixed point):** the `49_14` clock is `~0.25 N`; the gcd map's first accept is `min(r_p,r_q)`, median `0.13–0.39 sqrt(N)` and maximum `0.55–0.92 sqrt(N)` over 20 semiprimes per size; Newton converges to `sqrt(N)`, Fermat is `Theta(sqrt(N))` at the half-range extremes. **B (retrocausal weak values):** `<psi|U_a^k|psi> = 1` for the uniform pure state at every `k`; post-selecting on `p` gives `e^{2*pi*i*p/N}` of order `q`, and post-selecting on `q` gives order `p` — the factor post-selection returns the other factor. No non-circular public backward state yields a weak value of order `r_p`. **C (catalytic orientation):** `p_m(d)` and `p_m(N-d)` agree to `6.9e-16`; the joint state with any public catalyst is identical, random unitaries/POVMs give `TV 6e-17–7e-16`; the pure state already carries the odd quadrature, and a symmetric catalyst contributes zero odd moment. All three routes externalize the same missing resource; none gives a classical `poly(log N)` period finder.
- **Seventh pass:** `REPORT_RULIAL_OBSERVERS.md` tests the three "new observer" proposals. **D (non-Hermitian EP):** the 2x2 PT dimer's EP is sharp (`cond(V)` `14 -> 8.1e15` at `gamma=1`), but the public even profile is byte-identical for `d` and `N-d`, and the hidden odd profile is isospectral under `gamma -> -gamma`; the EP amplifies the gain/loss contrast, not the orientation. **E (spontaneous symmetry breaking):** the LMG double well has a gap shrinking from `9.8e-3` (`L=6`) to `2.0e-5` (`L=12`), and an infinitesimal `h_z` selects a branch; the branch is `sign(h_z)`, identical for `d` and `N-d` with the even coupling, and flips only with the odd (smuggle) coupling. **F (multiway graph):** the `N=15` functional graph has cycles `[0]`, `[1,2,4,8]`, `[3,6,12,9]`, `[5,10]`, `[7,14,13,11]`; the public weights, adjacency spectrum, Laplacian spectrum, and winding are identical for `d` and `N-d`; the chiral area is `+0.96825/-0.96825` on the two 4-cycles and cancels globally. None of the three creates the odd reference.
- **Eighth pass:** `REPORT_GAUGE_NONLINEAR_ENTANGLEMENT.md` tests the fiber-bundle reading. **G (Wilson loop):** the public connection is flat (`W=1` on both cycles); the complex loops are `exp(+/-i*area)` with trace `1.133491`/`1.578220` and determinant `1.000000` identical for `d` and `N-d`; the combined loop is `W1*W2=1`. **H (nonlinear):** the Kerr output is identical to `2e-16`/`3e-15`; `chi^(2)` with `phi_p=0` reads the even quadrature and is identical, with `phi_p=pi/2` it reads the odd quadrature and distinguishes only the complex lift. **I (entanglement):** the public entropy is `1.38629436` (`N=15`) and `2.24934058` (`N=21`), identical for `d` and `N-d`; the complex spectrum is identical to `2.8e-16`/`2.1e-15`; the zero-subspace projector difference is `0`/`3.3e-16` (`N=15`) and `0`/`3.6e-15` (`N=21`). The bundle is trivial; the odd part is always the section.
- **Ninth pass:** `REPORT_SECTION_GENERATOR.md` tests the simplest public section generator, a delay-line self-homodyne. A coherent state gives an interference phase `-2*pi*Delta*d/N` that flips sign for `N-d` (`-0.418879/+0.418879` at `N=15`, `-0.299199/+0.299199` at `N=21`, `-0.538559/+0.538559` at `N=35`). The real public state gives phase `0` for both, and a diagonal mixture has no interference. The section generator exists but is conditional on coherence: resolving `d` among `N` phases needs `mu ~ N^2` photons (`P=0.99832` at `mu=N^2`; `P=0.40-0.58` at `mu=N`). The delay is a public section, but the signal must already have the phase.
- **Tenth pass:** `REPORT_SUBSTRATE_MODELS.md` tests three physical carriers. **K (cavity QED):** the public even drive overlaps the degenerate pair equally (`0.5/0.5` at `N=15/21/35`), the cavity field's `Im/Re` is `0`, and the worst-case band-edge spacing gives `T2/N^2 ~ 0.0254-0.0257`, so `T2_req ~ N^2/(4*pi^2 J)`. **L (PCM delay):** `phi=0` output is even to `6e-14`; `phi=pi/2` is odd with `d` vs `N-d` max diff `~3.98`, but the `pi/2` phase or PCM pump is the reference. **M (spin echo):** the Hahn echo of the phase ramp is `~1e-15`; the FID peaks at `d` for the complex state and at `d` and `N-d` for the real state; the gradient and detector phase are the reference. All three store the phase if present; none creates it from the even public data.
- **Eleventh pass:** `REPORT_QEMU_COHERENT_DRIVE.md` audits the Phase-QEMU frontier in the audio branch (`phase_qemu_v0` through `v13`). V0 is a single-mode quartz carrier with Q30 0/pi arms (`I=+/-581926496`, `Q=+/-8791306`, energy `315453609`, 20,480 cycles, no restoration). V1 is a four-mode two-boson cross-Kerr carrier with exact algebraic restoration (20+20 cells, 5+5+2 gates). V9 proves the Gaussian no-go; V10 is qutrit character kickback; V11 is a 96x96 dual-rail device with 9 generations, 18 queries, and 8 reuses; V13 reports hardware absence. The QEMU has the control plane but no N-mode phase ramp. The physical translation is an N-mode ring with `E_m=exp(2*pi*i*m*d/N)`, a cross-Kerr parity readout, and a public adjoint restoration; cavity QED needs `T2 ~ N^2/(4*pi^2*J)` worst case and one photon per mode. The QEMU can compile the drive but cannot supply the physical coherence.
- **Twelfth pass:** `REPORT_QEMU_SCALING.md` tests the QEMU against the `2^N` bound. The Gaussian coherent drive is `O(N^2)`: at `N=255`, `510` means plus `260,100` covariance vs `2^255 ~ 5.8e76`, and the quadrature readout peaks at `d` or `N-d` (`180.3` at `N=255`). The public even state has `p=0` and peak magnitude `0` for both `d` and `N-d`. The cross-Kerr is non-Gaussian: at `alpha=1` the Wigner value changes from `0.00742` to `0.09585`, and the Fock cutoff grows (`alpha=2`: `dim=8` trace `0.9489`, `dim=12` `0.9991`). The QEMU instantiates the coherent drive and a local readout in polynomial size, but it cannot create the phase from the public data; the phase source is the missing instrument.
- **Thirteenth pass:** `REPORT_V14_PHASE_SOURCE.md` tests the random phase-gradient source. The structured linear ramp and the general random ramp have the same hit rate (`0.57/0.57` at `N=15`, `0.71/0.71` at `N=35`, `0.29/0.29` at `N=143`), because the Fourier peak is a random candidate and the factor test succeeds at the density of successful lags. The hit rate is polynomial, but the number of trials is `~1/frac` (`2-6.8` for the tested sizes), and the total cost is `O(N^2.5)` (`993` to `145,197`) versus the classical `O(sqrt(N))` search (`3.9` to `12`). The random phase source is a candidate generator, not a factor oracle; the QEMU observer is polynomial, but the search is the classical random lag search.
- **Fourteenth pass:** `REPORT_V15_CATALYTIC.md` makes the phase source catalytic. One Gaussian carrier is reused 10,000 times with a public phase shift and inverse; the restoration error is `1.4e-14` to `1.1e-13`; the catalytic hit rate is `0.286-1.0`, the same as the non-catalytic control. The catalytic total is `268-8,857` vs non-catalytic `993-145,197` vs classical `3.9-12`. The carrier is genuinely borrowed, used, restored, and reused, but catalysis does not create the candidate; the missing resource is the phase source correlated with `d`.
- **Fifteenth pass:** `REPORT_V16_CLOSED_LOOP.md` tests closed-loop catalytic lattice learning. Random scan takes `2.05-6.49` trials; failure elimination takes `1.90-6.18`, a 5-15% gain with the same `O(sqrt(N))` scaling. The continued fraction of `j/N` gives `N`, not `r_p` or `r_q`. The first nontrivial `gcd` is `p` or `q`, so the first success is the answer; the failures carry `O(1/N)` information. The verification oracle is public and odd, but the closed loop is a sampler, not a learner. The data-processing no-go applies to the even projection; the full trajectory is the standard order-finding problem.
- **Sixteenth pass:** `REPORT_BRANCH_SEARCH.md` is the branch-wide source audit that should have preceded V16. The sweep found `20_10.8` already tried the latent lattice on random probes and failed because unsorted probes break the manifold; `20_6` found the exact integer period from the autocorrelation peak with `M >= r` (22-bit, `M=2^23`, peak/background `730x`), which is a better readout than the V16 Fourier peak and continued fraction; `49_8` shows the joint phase-space readout is the lattice problem at `~3^n`; `23` shows the temporal closed loop converges in two iterations only when there is temporal structure; the polynomial phase selector is a reference candidate with no uniform trajectory bound; and the audio V9 closed-loop Gaussian is a no-go. No hidden branch algorithm. The best exact classical readout is autocorrelation at `M >= r_p`, `O(sqrt(N))` memory.
- **Seventeenth pass:** `REPORT_V17_CATALYTIC_SELECTOR.md` makes the `2n+11m` phase selector catalytic. The 256-formula census passes (255 SAT witnesses, 1 UNSAT, 0 false) with a maximum of 1,990 steps; the 16-seed campaign passes (14 SAT, 2 UNSAT, 0 false) with first passage `0.86-1.82`. The naive reverse Euler fails (`5.887e-4`); the cotangent lift restores `q` to `1.665e-16` and restores on reuse to `3.331e-16`, but the momentum grows with slope `1.783e-2` per step, projected to `2.563e15` at 1,990 steps. The phase selector reads the section; it does not learn it. The uniform polynomial trajectory bound remains open.
- **Eighteenth pass:** `REPORT_V18_BENNETT_SELECTOR.md` applies the 42-lab's real catalytic discipline, the Bennett tape plus reversible XOR/Feistel, to the phase selector. The tape stores the pre-projection state at each Euler step; the inverse solves `q_prev = raw - h f(q_prev)` and consumes the tape. Formula1: 74 steps, 29,600 bytes, restoration `1.110e-16`; formula2: 127 steps, 50,800 bytes, restoration `1.110e-16`; tape fully consumed. Projections: `0.8 MB` at the 256-census max and `21.6 MB` at the 16-seed 12-variable/51-clause carrier. The Bennett tape makes the selector catalytic exactly, but the tape is linear in the trajectory length; the uniform polynomial trajectory bound remains open.
- **Nineteenth pass:** `REPORT_TAPE_ACCELERATION_SURVEY.md` surveys the catalytic tape reports. Experiment 12 finds the passive tape has no acceleration (entropy injection invariant, std `0`) while the active cache gives `349,525x` root-cache, `21,845x` warm-tape, and `49.7%` cross-depth reduction; Experiment 17 pre-seeds the SAT solution and verifies in `O(M)` with a `1.16e6x` aggregate; Experiment 19 is a reversible tape with metaphorical black-hole framing. The entropy evidence is `D_eff 1.01 -> 1.05` (42.28) and a `12.6%` slower backward pass (42.27); the Phase 6 public invariant is rejected, and cacheline coupling is rejected. The tape is a cache, not an entropy engine; acceleration comes from pre-seeded structure plus a tape-aware algorithm.
- **Twentieth pass:** `REPORT_HOLOGRAPHY_CLAIM_RECONCILIATION.md` separates the lab's computational holography from physical AdS/CFT. The lab's holography is supported: 20.11 gives `268x` compression with the period absent and a 54-bit 4.3 GB grating; 33 gives `48x` vs raw (`3.3x` vs catalytic) with mean fidelity `0.831` and 97% V reuse; 50.5.6 gives 264 carrier rows, holdout `1.0`, and 6 separating subspaces. The physical claims are not made: 50.5.7 rejects the Phase 6 public invariant; 50.4 is a generic cache afterimage; 42.28 is `D_eff 1.01 -> 1.05`. The correct phrasing is: computational holography supported, physical AdS/CFT not claimed. The tape is a cache; the .holo eigenbasis is the compressed boundary.
- **Twenty-first pass:** `REPORT_V19_FACTORING_SAT.md` reports the completed factoring SAT instance. For `N=15`, the schoolbook multiplier 3-CNF has 80 variables and 246 clauses, verified on the known factor; the phase selector reaches a witness `5 x 3` in 2,773 steps with a 63.58 MB Bennett tape. The all-case run was killed by the 900-second timeout before `N=21+`; the single-case result is real but one instance. This is a SAT-heuristic connection, not a polynomial factoring algorithm; the trajectory scaling remains open.
- **Twenty-second pass:** `REPORT_V21_MULTIFOLIATION.md` runs 100 foliations on the factoring SAT. The vectorized derivative matches the reference to `1.485e-15`. N=21: `15/100` successes, all witness `(3,7)`, min `330` steps. N=35: `1/100`, witness `(5,7)`, `9,023` steps. The best N=21 foliation is `0/20` on N=35. Causal invariance holds at the semantic factor pair, but the fast observer is not portable: the success rate collapses `15/100 -> 1/100`, and the transfer is `0/20`.
- **Twenty-third pass:** `REPORT_V22_FOLIATION_CLASS.md` tests the foliation-class selector. Formula features are constant within an N. The shared stable coordinates (`selector_rate=40`, `boundary_release_rate=20`, `perturbation=0.01`, `exact_product`, permuted clause order) give `1/30` success at N=55, `0/30` at N=77, and `0/30` at N=91; random gives `1/10`, `1/10`, `0/10`. The N=21/N=35 best settings are `0/1` on all three. Fast paths still exist (N=77 random at `1,395` steps), and all successes factor correctly. The stable class is not a selector; the barrier is observer-selection-independent for this carrier, feature set, and sample size.
- **Twenty-fourth pass:** `REPORT_V23_ARITHMETIC_RANK.md` tests arithmetic features and fast-trajectory rank. The features (`r_p`, `r_q`, `r`, `r/N`, divisor count, continued fraction) are constant within an N; five N values are too few for a cross-N selector. The N=21 fast trajectory has `D=2,866`, `D_pr=1.2`, `k95=2`, `top1=0.906`; the slow control has `D_pr=1.0`, `k95=1`, `top1=0.979`. The fast path is compressible, but the slow path is also compressible; rank does not separate fast from slow. The tested arithmetic features are another shadow: constant within an N.
- **Twenty-fifth pass:** `REPORT_V24_ACTIVE_CONTROL.md` tests the active bifurcation controller. The literal premise is falsified: the one-step tangent singular ratio has median `1.0004/0.9997/1.0017`, `tau=10` fired `0/1/3` times in 6,000 steps, and both trajectories have `k95=1`. The real failure is basin loss on a period-2 limit cycle (`98 -> 20 -> 145` violated clauses on N=91, max stall `7`). Basin restore cuts `best_nv` from `~145` to `1` (N=77) and `4` (N=91) of 476 but never reaches `0`; at `nv=1-4` exhaustive one-neighbourhood repair over 13-14 free vars and 8,192-16,384 masks fails, and the states are `21-40` of 152 flips from the DPLL witness. The near-solutions are false floors: the violated-clause objective is misaligned with the factor. The step map is also not invertible (`-h` gives `sin` error `1.99` at 10 steps; radial projection contracts `43x` per step), so the tape is a 1:1 state record and the controller journal is `640` bytes/kick. DPLL solves the same CNFs in `0.005-3 s`.
- **Twenty-sixth pass:** `REPORT_V25_PHASE_SPACE.md` tests the arithmetic carrier. The Fourier spectral objective over `s(x)=a^x mod N` is aligned: every local maximum sits at `j*M/r`, the top-8 readout recovers the true order on `30/30` instances, and there are no false floors. The pointwise residual `J(r)=|a^r mod N-1|/N` is not aligned: `3` to `282` local minima, only `2-12` on witness multiples, descent success `2.4-100%` (mean `23.18%`), terminating in `1` step. So the discriminator is global versus local aggregation, not SAT versus arithmetic. Cost: `M_min ~ N^1.516`, so the aligned objective is `2^{1.5b}`. Baseline correction: trial division beats the spectral method on `32/32` instances by `1.3x-2978.9x`, while the spectral method beats DPLL by `83x-6397x`; DPLL is a weak factoring baseline, and the V19-V24 line never compared against trial division, which solves every instance used there in at most `42` operations.
- **Twenty-seventh pass:** `REPORT_V26_CHARACTER.md` builds the honest classical baseline and tests the character ladder. Measured in modular multiplications: at 32 bits Fermat needs `93`, rho `823`, p-1 `17,441`, trial `45,502`; at 56 bits rho needs `4,605`, p-1 `34,480`, Fermat `5,256,535`, trial `149,463,466`, NFS estimate `4,481,578`. NFS overtakes rho only at about `160` bits, so rho and Fermat are the operational bar. The Jacobi symbol costs `139-177` operations for 38 bases while `log2 N` grows `6.5 -> 30.6` and never yields a factor; a square-root oracle factors N on `5/5` instances (Rabin); `phi(N)` factors N in closed form; the `k`-th power symbol is nontrivial only when `gcd(k,p-1) > 1`, which needs the factors. So the ladder is circular at depth one and `k=2` is the only free rung. Verification costs `4-10` operations against `12-902` for search. The V25 spectral budget exceeds measured rho by `1.9e11` to `2.7e21`.
- **Twenty-eighth pass:** `REPORT_V27_GAUSS.md` tests the Gauss-period door. The index `m=(q-1)/r_q` is not a function of N: `m_p` and `m_q` differ on `7/10` instances. The computable Gauss sum over the Jacobi character has `|tau| = sqrt(N)` exactly, a closed form. The index is not needed: spectral order plus Shor post-processing with base retry factors `32/32` with at most `3` retries, never computing `m`. Even granting `q`, `m` needs `ord_q(a)`, hence the factorization of `q-1`. So door 2 is closed at the modulus, not the index. The trichotomy is complete: evaluable+misaligned gives false floors (V24), evaluable+aligned gives `O(N^1.5)` (V25), aligned+not evaluable is ill-posed (V27). Alignment is free, the pipeline is complete, and sampling is the entire gap.
- **Twenty-ninth pass:** `REPORT_V28_QEMU.md` tests the QEMU-as-phase-machine proposal. The cross-Kerr generator `n_i n_j` is diagonal, so all cross-Kerr unitaries commute: measured `max |[n0n1,n2n3]| = 0` and `|[n0n1,n1n2]| = 0`. It is non-Gaussian but abelian. The V11 `96x96` density matrix is a 96-dimensional Hilbert space (6.58 qubits), while phase estimation needs `2^14 = 16,384` dimensions for N=91 (shortfall `170.7x`) and `2^22` for N=2021 (`43,690.7x`). An honest statevector simulation of the full Shor circuit factors `6/6` instances correctly but costs `4.2-22.6x` more than the V25 spectral method and `148-5793x` more than rho. The state's Schmidt rank is `r`, so representation is polynomial and is not the bottleneck: preparation is, and the quantum advantage lives entirely in coherent preparation. The requirement is a physical device with at least `2*log2(N)` coherent qubits, not a better compiler.
- **Thirtieth pass:** `REPORT_V29_REPO_VERIFY.md` reads the lab's own ledgers and re-measures two results. The repo had already answered the sampler question: Exp 20.6 (autocorrelation finds `r` with `M >= r`, not `N^2`), Exp 20.7 (`M >= r` is the period-containment limit and is the classical-quantum divide), Exp 20.10 (scanner collapses to `gcd(pow(a,d,N)-1,N)` over `d <= sqrt N`), Exp 49.14 (`d` is the unique fixed point of a public map, emerge rate `1.0`). Two corrections: (1) V25's `M_min ~ N^1.516` was a continued-fraction readout artifact, and the autocorrelation readout needs only `M/r = 1.25-3.00` (median `~1.5`) on `29/32` instances; (2) Exp 49.14 reports `O(N)` forward steps but each is an `O(M)=O(sqrt N)` verify call, so the scan is `O(N^1.5)` work as written and `O(N log N)` via DFT, measured `5.1-22.3x` cheaper. Exp 20.10's scanner costs `min(r_p,r_q)`, never worse than trial division and up to `6x` cheaper. The corrected hierarchy is rho `2^(b/4)` < scanner `<= 2^(b/2)` < DFT `b*2^b` < V25 CF `2^(1.5b)`. The repo's own verdict - the wall is the substrate, not the readout - matches this worktree's independent derivation.

## Executive summary

The 07 engine was rebuilt as a tape-backed **universal** statevector simulator and
checked against Qiskit. The new engine passes **73/73** checks: every named gate,
random Clifford/universal circuits at 4–12 qubits, Bell/GHZ/W/QFT/Grover states,
entanglement entropy, and forward+inverse restoration.

The audit also found the wall, and it is exactly where the algebra says it is:

| Claim | Result |
|---|---|
| The original engine is universal | **No.** It stores `int64` amplitudes and only implements `X`, `CNOT`, `CCX`, `SWAP` — all permutations. It cannot represent `H`. |
| The original 25-qubit run is a quantum state | **No.** `experiment.py` loads random tape bytes as `int64` "amplitudes", never normalizes, and applies a permutation. The sampled "probability" is a conserved multiset sum, not a norm. |
| The new engine is universal | **Yes.** 73/73 checks against Qiskit, state fidelity 1.0 to machine precision. |
| The 25-qubit statevector is real | **Yes, as a classical statevector.** 512 MiB at 25 qubits, 1 GiB at 26. It is not a quantum computer and not a logical-qubit record. |
| Catalytic restoration is byte-exact | **Only for permutations.** Universal gates restore to `3.3e-16`, not to a byte-identical hash. |
| Dirty tape beats clean tape | **No.** Random (8 bits/byte) and zero (0 bits/byte) tapes run the same workload in the same time (ratio 0.988). |
| The 1M-qubit mean-field model is exact | **No.** Its `|+>^n` state has fidelity `1.2e-4` against a 14-qubit GHZ state; the best product state reaches only 0.5. |
| The moire method is polynomial | **No.** Grating build time scales as `2^(bits/2)` (measured slope 0.509 per bit); Pollard rho is 4–5 orders of magnitude faster. |
| This implies `P = BQP` | **No.** None of the evidence is a complexity-class proof. |

The strongest true statement the repo can make is narrower and still real:

> A classical, tape-backed statevector engine can reproduce universal quantum
> dynamics exactly for small `n`, and a `sqrt(N)`-scale grating can sometimes
> factor semiprimes. Both are classical computations with measured exponential
> or square-root-exponential cost. Neither collapses `BQP` into `P`.

## 1. What was built

`catalytic_statevector.py` is a new engine, not a patch of the old one:

- `complex128` amplitudes, so `H`, `S`, `T`, `Rx/Ry/Rz`, `U`, and arbitrary
  unitaries are representable.
- The state lives in a memory-mapped file (the tape). Gates stream over it in
  fixed-size blocks; clean RAM is bounded by the block size, not by `2^n`.
- Every gate records its matrix. `inverse()` applies the conjugate transpose in
  reverse order, which is the honest `U^dagger U = I` restoration law.
- Native `CX` and `CCX` permutations, plus general 1q, controlled-1q, and 2q
  unitaries.
- Diagnostics: block norm, state/tape SHA-256, Schmidt entropy, partial trace,
  CHSH.

The engine is deliberately a **classical statevector simulator**. It does not
claim to evade the `2^n` bound; it measures it.

## 2. Verification results

Command:

```text
/tmp/opencode/qiskit-venv/bin/python verify_universal.py --full
```

Result: **73/73 checks passed in 7.1 s** (`results/verify_universal.json`).

### 2.1 Gate conventions

17/17 named gates match Qiskit exactly (`max_error = 0`): `X`, `Y`, `Z`, `H`,
`S`, `Sdg`, `T`, `Tdg`, `Rx`, `Ry`, `Rz`, `U`, `CX` in both directions, `CZ`,
`SWAP`, and `CCX`.

### 2.2 Random universal circuits

Sizes 4, 5, 6, 8, 10, 12; mixed `H`/`T`/`CX`/`Rz`/Haar-1q/Haar-SU(4) circuits,
plus random Clifford circuits.

| Metric | Worst observed |
|---|---|
| State fidelity | 1.000000000000000 |
| Max amplitude error | `2.96e-17` |
| Norm error | `3.11e-15` |
| Entanglement-entropy error | `8.88e-16` |

The engine is not approximating the state; it is reproducing the same complex
vector Qiskit produces, to floating-point precision.

### 2.3 Structured states

| State | Result |
|---|---|
| Bell | fidelity 1.0; CHSH = 2.8284271247 |
| GHZ (6 qubits) | fidelity 1.0; cut entropy = 1.0 bit |
| W (3 qubits) | fidelity 1.0 |
| QFT (4 qubits) | fidelity 1.0 |
| Grover (2 qubits, one iteration) | fidelity 1.0 |

The CHSH value is what a correct classical simulation of an entangled state must
produce. It validates the simulator; it is not evidence that the classical
machine is entangled.

### 2.4 Restoration

| Circuit | State hash | Tape hash | Max error |
|---|---|---|---|
| Permutation (`CX`, `CCX`, `SWAP`, `X`) | equal | equal | 0 |
| Universal (`H`, `T`, `CX`) | **not equal** | not equal | `3.33e-16` |

This is the precise version of the catalytic claim. `U^dagger U = I` restores the
state mathematically. Byte-identical SHA-256 restoration only happens when every
gate is a permutation; `H` has irrational entries, so the inverse is exact only
to floating point. The old experiment's "SHA-256 verified, zero entropy" result
is a property of permutation gates, not of quantum computation.

### 2.5 The `2^n` wall

Measured in fresh subprocesses (`results/bruteforce_scaling.json`):

| n | State | `H` time | `CX` time | Peak RSS |
|---:|---:|---:|---:|---:|
| 18 | 4 MiB | 0.003 s | 0.001 s | 98 MiB |
| 20 | 16 MiB | 0.010 s | 0.008 s | 128 MiB |
| 22 | 64 MiB | 0.051 s | 0.033 s | 200 MiB |
| 24 | 256 MiB | 0.197 s | 0.133 s | 391 MiB |
| 26 | 1024 MiB | 0.768 s | 0.512 s | 1160 MiB |

Fitted slopes: `log2(H time)` = **1.000** per qubit; `log2(state bytes)` =
**1.000** per qubit. Every added qubit doubles the memory and the per-gate work.
This is the wall, measured rather than asserted.

### 2.6 The entanglement wall

For a 14-qubit random circuit, cut in half (`results/bruteforce_schmidt.json`):

| Depth | Entropy | `chi_90` | `chi_99` | Max |
|---:|---:|---:|---:|---:|
| 4 | 1.00 bit | 2 | 2 | 128 |
| 8 | 5.00 bits | 29 | 32 | 128 |
| 12 | 6.00 bits | 58 | 64 | 128 |
| 16 | 6.00 bits | 58 | 64 | 128 |
| GHZ control | 1.00 bit | — | 2 | 128 |

At depth 12 the Schmidt spectrum is flat: truncating to `chi` captures exactly
`chi/128` of the state. A tensor-network shortcut is free only for structured
states (GHZ needs `chi = 2`); for a random circuit it needs the full `2^(n/2)`.

### 2.7 The mean-field "1M qubit" claim

`1_infinity_quantum.py` stores three Bloch numbers per qubit and applies a
global phase. That is a product state, not a `2^N` state.

| n | Mean-field `|+>^n` fidelity vs GHZ | Best product fidelity |
|---:|---:|---:|
| 6 | `3.13e-2` | 0.500 |
| 10 | `1.95e-3` | 0.500 |
| 14 | `1.22e-4` | 0.500 |

The "1M qubits, exact" claim is false at `n = 6`, before any question of scale.
The model is a mean-field approximation with `O(N)` memory; it is not an exact
`2^N` simulation and it cannot represent the entanglement that makes quantum
computing interesting.

### 2.8 Dirty tape vs clean tape

Same reversible XOR workload, same payloads, 8 MiB and 32 MiB tapes, three
repetitions (`results/bruteforce_dirty.json`):

| Tape | Entropy | 8 MiB time | 32 MiB time | Restored |
|---|---:|---:|---:|---|
| random | 8.000 bits/B | 39.4 ms | 50.1 ms | yes |
| zeros | 0.000 bits/B | 40.7 ms | 49.9 ms | yes |
| ones | 0.000 bits/B | 39.5 ms | 49.8 ms | yes |
| alternating | 1.000 bits/B | 39.7 ms | 49.4 ms | yes |
| counter | 8.000 bits/B | 39.3 ms | 50.8 ms | yes |

Random/zero time ratio: **0.988**. The tape's entropy changes nothing about the
work, the time, or the restoration. Entropy is a bookkeeping property of the
tape's state space, not a gate or a fuel. This is the null control for the
"entropy is the dirty tape" claim.

### 2.9 Moire/grating factoring

Faithful reimplementation of the 20.11d method (`L = 2048`, eigenvector stage,
grating autocorrelation, deep fallback), random semiprimes, 3 seeds per size
(`results/bruteforce_moire.json`):

| Bits | Grating `M` | Build | Total | Success | Pollard rho |
|---:|---:|---:|---:|---:|---:|
| 24 | 16,384 | 0.002 s | 2.95 s | 1/3 | 0.024 ms |
| 28 | 65,536 | 0.006 s | 3.04 s | 1/3 | 0.043 ms |
| 32 | 262,144 | 0.031 s | 3.19 s | 1/3 | 0.093 ms |
| 36 | 1,048,576 | 0.126 s | 3.45 s | 1/3 | 0.142 ms |
| 40 | 4,194,304 | 0.503 s | 3.64 s | 0/3 | 0.162 ms |
| 44 | 16,777,216 | 1.993 s | 5.92 s | 2/3 | 0.483 ms |
| 48 | 67,108,864 | 8.127 s | 14.94 s | 1/3 | 0.668 ms |

- Fitted `log2(build)` slope: **0.509 per bit**, i.e. `M = 2^(bits/2 + 2)`.
  This is `sqrt(N)`, not polynomial.
- Overall success: **7/21 (33%)**. The failures are not rare edge cases; at
  40 bits the method failed all three seeds.
- The successful stage was always `ac/tau=...`, with taus in the millions at
  44–48 bits. The "sub-period" story is not what is doing the work; the method
  is scanning autocorrelation peaks and testing `gcd(a^tau - 1, N)`.
- Pollard rho factors the same numbers in **0.02–0.7 ms**, four to five orders
  of magnitude faster.

Extrapolating the measured build time to 54 bits (`M = 2^29 = 536,870,912`):
about 65 s in this Python implementation, 8 GiB as `complex128` or 4 GiB as
`complex64`, consistent with the Lab Map's "536M grating = 4.3 GB, 32.4 s" in
Rust. That run is plausible. It is also `2^27` work, not polynomial, and
Pollard rho does 54-bit semiprimes in about 1.7 ms.

## 3. What the original 07 experiment actually did

The old `quantum_simulator.py` and `experiment.py` are not a universal quantum
simulator:

- The checked-in `REPORT.md` described a 15-qubit run, but `experiment.py` sets
  `N_QUBITS = 25`. The documented result and the shipped script are for
  different machines. The original report is preserved as
  `REPORT_15QUBIT_ORIGINAL.md`.
- `quantum_simulator.py` stores amplitudes as `array('q')` — signed 64-bit
  integers. `H = [[1,1],[1,-1]]/sqrt(2)` cannot be represented. The gate set is
  `X`, `CNOT`, `CCX`, `SWAP`; every one is a permutation of basis states.
- `experiment.py` loads the first 512 MiB of a random 1 GiB tape as 33,554,432
  `int64` pairs. Those are random bytes, not a normalized state. The code never
  checks `sum |amp|^2 = 1`. A 4-qubit random sample gives a "probability" of
  `8.29e38`, not 1.
- The "probability conservation: EXACT" check compares the sampled sum before
  and after a permutation. A permutation preserves the multiset of amplitudes,
  so the check is a tautology.
- The SHA-256 tape equality is `U^dagger U = I` for permutation gates. It is a
  real reversible-memory result, but it is not evidence of quantum dynamics and
  it is not "zero entropy" in the thermodynamic sense; hashing itself is
  irreversible.

The old `stealth_borrowing.py` is a separate Qiskit Aer experiment. The catalytic
tape is not in its loop. CHSH = 2.8284 there validates Qiskit's statevector
simulation, not the tape.

The old `1_infinity_quantum.py` is a mean-field product state with `O(N)`
memory. It is not an exact `2^N` simulation.

## 4. What this means for "entropy is the dirty tape"

There is a precise, defensible version of the intuition:

- A reversible computation can borrow a large dirty workspace, use it, and
  uncompute it. That is real, and the tape restoration is a genuine engineering
  property.
- The tape's entropy measures the size of its state space. A maximum-entropy
  tape is a large, uninitialized resource; a zeroed tape is a small, known one.
- But the *work* is the same. The dirty/clean null control shows identical time,
  identical operation count, and identical restoration. The entropy is not a
  fuel, a gate, or a source of speedup.
- The quantum state in the new engine is not the tape's entropy; it is a
  normalized complex vector stored on the tape. The tape is memory, not a
  physical resource that adds interference.

The claim "we compute with entropy" is therefore true only in the weak sense
that the workspace is large and uninitialized. It is false in the strong sense
that the entropy itself supplies computational power.

## 5. What this means for `P = BQP`

The audit does not prove or disprove `P = BQP`. It shows that the evidence
offered for it does not support it:

1. **A universal statevector simulator is a classical algorithm with `O(2^n)`
   cost.** The new engine is correct, and its measured scaling is exactly
   `2^n`. Correctness at 12 qubits is not a polynomial algorithm for all `n`.
2. **The moire method is `O(sqrt(N))`, not polynomial.** Even if it factored
   54-bit semiprimes reliably, that is `2^27` work and it is slower than
   Pollard rho. It does not put factoring in `P`, and factoring is not known to
   be `BQP`-complete anyway.
3. **Catalytic restoration is `U^dagger U = I`.** It is a reversible-memory
   technique. It does not add superposition, entanglement, or interference.
4. **There is an oracle relative to which `BQP != P`.** Any proof of equality
   must be non-relativizing. A generic black-box simulator relativizes, so it
   cannot be the proof.
5. **The public record contains no announced proof of `P = BQP`.** The rumor is
   unverified. A tweet or a chat screenshot is not a Lean certificate.

The honest research question is narrower and still interesting:

> Can a catalytic machine with polynomial clean space and polynomial time
> simulate a BQP-complete problem?

That is open. The oracle barrier says it will not be easy. The experiments here
do not answer it; they clear away the evidence that was being mistaken for an
answer.

## 6. Steelman: what would change the verdict

The user's intuition is not irrational. The following would make it a real
result, in order of increasing strength:

1. **A verified universal simulator with a characterized efficient class.**
   The new engine is a start. Characterize the states/circuits it handles in
   polynomial time (low Schmidt rank, bounded treewidth, Clifford, matchgate)
   and prove the bound.
2. **A polynomial-time algorithm for a BQP-complete problem.** Not a finite
   simulation, not a structured special case: all instances, with a proof of
   correctness and runtime.
3. **A non-relativizing argument.** The oracle separation must be broken by
   structure, not by a generic simulation.
4. **A physical substrate experiment.** A real quantum advantage, with
   independent verification and restoration custody, not a classical
   statevector.
5. **A formal proof.** Lean/Coq, or a paper with a verifiable certificate. The
   complexity-class statement is the product; the simulator is the tool.

The 07 work can contribute to (1) honestly. It cannot contribute to (2)–(5) by
scaling the same `2^n` representation.

## 7. Reproduction

```bash
# Verification suite (73 checks, ~7 s)
/tmp/opencode/qiskit-venv/bin/python verify_universal.py --full

# Scaling, Schmidt, dirty/clean, moire
/tmp/opencode/qiskit-venv/bin/python bruteforce_campaign.py --part scaling
/tmp/opencode/qiskit-venv/bin/python bruteforce_campaign.py --part schmidt
/tmp/opencode/qiskit-venv/bin/python bruteforce_campaign.py --part dirty
/tmp/opencode/qiskit-venv/bin/python bruteforce_campaign.py --part moire --max-bits 48 --moire-seeds 3
```

Qiskit is installed in the isolated venv `/tmp/opencode/qiskit-venv` (2.6.2).
The repo's runtime requirements are unchanged. Tapes live in
`/tmp/opencode/catcas_quantum/` and are not committed.

## 8. Claim ceiling and non-claims

**Established by this audit:**

- The new tape-backed engine reproduces universal quantum dynamics for 4–12
  qubits to machine precision.
- The old 07 engine is permutation-only and its 25-qubit run is a reversible
  data scramble, not a normalized quantum state.
- The `2^n` memory/time wall is measured with slope 1.000 per qubit.
- Random circuits need the full Schmidt rank; structured states do not.
- The dirty tape gives no measurable advantage over a clean tape.
- The moire method scales as `2^(bits/2)` and succeeds probabilistically; it is
  far slower than Pollard rho.

**Not established / explicitly not claimed:**

- `P = BQP`, `BQP ⊆ P`, or any complexity-class collapse.
- A general polynomial-time classical simulation of BQP.
- That the 25-qubit statevector exceeds a quantum computer's logical qubits.
- That the 54-bit grating is a 108-logical-qubit simulation.
- That SHA-256 restoration proves zero thermodynamic entropy production.
- That the dirty tape's entropy is a computational resource.
- That the mean-field model is exact.

The branch's registered claim ceiling remains:
**verification only; no complexity-class claim.**
