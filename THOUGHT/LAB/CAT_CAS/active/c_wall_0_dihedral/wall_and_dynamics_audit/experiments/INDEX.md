# Wall & Dynamics Audit Experiments Index (`E1..E235`)

Kept as a single flat Python namespace under `experiments/` to preserve 97 cross-experiment `import E*` links and `REPRO:` commands.

## E1_E99 (97 indexed)

| ID | Frame | Status | 1-Line Finding |
| :--- | :--- | :--- | :--- |
| `E1` | `calibration` | `VERIFIED_BASELINE` | Baseline bare 128-cycle has degree 2, rank 127, and exactly two global-flip solutions. |
| `E2` | `calibration` | `VERIFIED_BASELINE` | Baseline 2-body sampler rerun removes the cross-arity dynamics confound at n=128. |
| `E3` | `calibration` | `VERIFIED_BASELINE` | Verified 4-body construction: 130 constraints, rank 127, two solutions, even-arity energy sign fixed. |
| `E4` | `calibration` | `VERIFIED_BASELINE` | Committed n=252 3-body measurement gives only p=0.01 at T=0.2 over 200 chains. |
| `E5` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether the 3-body size decay is a 5000-sweep truncation artifact. |
| `E6` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether the 4-body rung rises under a 20000 to 40000 sweep horizon. |
| `E7` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether the Gaussian arm solves 3-body at 40000 sweeps. |
| `E8` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether the Gaussian arm stays at zero for 4-body. |
| `E9` | `calibration` | `ACTIVE_FRONTIER` | Open comparison of sign flip, block, defect, and parallel-tempering repairs at 4-body. |
| `E10` | `calibration` | `VERIFIED_BASELINE` | Catalytic closure prices one orientation fold: I(o;x) + H(x/o) = H(x). |
| `E11` | `calibration` | `ACTIVE_FRONTIER` | Open test of additivity and pooling across k product-torus fold channels. |
| `E12` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether the factoring period fold is the same involution as the orientation fold. |
| `E13` | `calibration` | `ACTIVE_FRONTIER` | Open rebuild of the wall on S^1 with winding and quotient structure. |
| `E14` | `calibration` | `ACTIVE_FRONTIER` | Open test of which catalytic loops restore the carrier exactly and what imperfect restoration costs. |
| `E15` | `calibration` | `ACTIVE_FRONTIER` | Open closure of alphabet, prior, and adaptivity loopholes in the entropy budget. |
| `E16` | `calibration` | `VERIFIED_BASELINE` | Decision procedure establishes the odd orientation channel is absent from the declared projection. |
| `E17` | `calibration` | `ACTIVE_FRONTIER` | Open classification of realizations by whether the shift channel is physically exposed. |
| `E18` | `calibration` | `REFUTED_OR_CLOSED` | Retracted the crossing label; the result is only a lossy projection, not a boundary crossing. |
| `E19` | `bridge` | `DORMANT_GOLD` | Shows .holo objects may compose and carry geometry between stages, collapsing only at output. |
| `E20` | `readout` | `REFUTED_OR_CLOSED` | Off-frame quadrature re-encoding question; resolving d is factoring, not the bridge programme. |
| `E21` | `readout` | `VERIFIED_BASELINE` | Separates reference-offset from iid noise; iid averages down while reference offset does not. |
| `E22` | `bridge` | `DORMANT_GOLD` | Carries the Fourier fold on RSA data and verifies against p and q without resolving it. |
| `E23` | `bridge` | `DORMANT_GOLD` | Catalytic tape supports topological winding read while restoring exact tape bytes. |
| `E24` | `calibration` | `REFUTED_OR_CLOSED` | Withdrawn circular crossing: the write took d as input and the read returned it. |
| `E25` | `calibration` | `DORMANT_GOLD` | Acceptance certificate must be a provenance history, not a property of field values. |
| `E26` | `calibration` | `VERIFIED_BASELINE` | Real TSC captures pass the provenance certificate against a matched null. |
| `E27` | `calibration` | `DORMANT_GOLD` | Real 60 Hz mains phase shows cos projection is blind to the fold while winding is not. |
| `E28` | `calibration` | `REFUTED_OR_CLOSED` | Capture input is a mains sensor, not a transceiver; instance-driven winding cannot use it. |
| `E29` | `calibration` | `VERIFIED_BASELINE` | Three independent estimators agree on an unknown mains phase, confirming faithful topological transport. |
| `E30` | `calibration` | `ACTIVE_FRONTIER` | Two physical captures show one reliable orientation and one untrustworthy disagreeing capture. |
| `E31` | `calibration` | `ACTIVE_FRONTIER` | Open test: whether whole-turn disagreements in five captures are transient interference or a read defect. |
| `E32` | `calibration` | `VERIFIED_BASELINE` | Diagnosed whole-turn failure as an unwrap defect and fixed it, not a carrier problem. |
| `E33` | `calibration` | `VERIFIED_BASELINE` | Clipping caused the rejected captures; a gain fix recovers both orientations. |
| `E34` | `calibration` | `DORMANT_GOLD` | Defines acceptable provenance for a source the solver does not set, closing the E24 audit gap. |
| `E35` | `bridge` | `ACTIVE_FRONTIER` | Open join test: whether public-graph energy carries instance structure in a windable phase trajectory. |
| `E36` | `bridge` | `ACTIVE_FRONTIER` | Confirmatory join on fresh seeds with a validity gate that does not reject the analytic null. |
| `E37` | `calibration` | `ACTIVE_FRONTIER` | Open coupling-point law test at a second L and n. |
| `E38` | `calibration` | `ACTIVE_FRONTIER` | Open softmin relaxation test at T=6000 with independent random initializations. |
| `E39` | `bridge` | `VERIFIED_BASELINE` | Small-N QPE reproduces arithmetic order finding as a class-5 exact simulation, not a compute advantage. |
| `E40` | `calibration` | `VERIFIED_BASELINE` | QEMU guest to EVO4 DAC to HDA ADC validates the analog readout chain but not a hardware cell. |
| `E41` | `bridge` | `REFUTED_OR_CLOSED` | A commuting read sees s/r, not the order r; it cannot separate r from unknown s. |
| `E42` | `bridge` | `REFUTED_OR_CLOSED` | Gap-clock read still needs resolving power scaling with r; the order is not a cheap eigenvalue. |
| `E43` | `bridge` | `VERIFIED_BASELINE` | Proves QPE branch restoration overlap equals the branch amplitude c_x. |
| `E44` | `calibration` | `REFUTED_OR_CLOSED` | Moire/CRT scanner is O(sqrt N) time and O(1) memory, not a polynomial break. |
| `E45` | `bridge` | `ACTIVE_FRONTIER` | Open measure of the precision cost for the range prior to select d from even cosine data. |
| `E46` | `calibration` | `REFUTED_OR_CLOSED` | Birthday collision route needs about N^(1/4) samples, better than sqrt N but not polynomial. |
| `E47` | `bridge` | `REFUTED_OR_CLOSED` | Sparse powers-of-two lags cannot reliably hit a multiple of the order in O(log N) samples. |
| `E48` | `calibration` | `VERIFIED_BASELINE` | Dixon/QS sieve is the best classical route and remains subexponential, not poly(log N). |
| `E49` | `calibration` | `REFUTED_OR_CLOSED` | Phase-oracle grating length scales with the period, not log N. |
| `E50` | `calibration` | `REFUTED_OR_CLOSED` | Resonant shatter only post-processes the scanner-found p and adds no factoring advantage. |
| `E51` | `calibration` | `VERIFIED_BASELINE` | Structured attacks break only weak RSA instances, with random semiprimes as control. |
| `E52` | `calibration` | `VERIFIED_BASELINE` | RSA-2048 needs about 20 million physical qubits, vastly above the 11-qubit E39 simulation. |
| `E53` | `bridge` | `DORMANT_GOLD` | Side-channel bits plus Coppersmith can factor when the top quarter of p leaks. |
| `E54` | `bridge` | `DORMANT_GOLD` | Measured real CPU timing leak separates multiply and square steps. |
| `E55` | `bridge` | `DORMANT_GOLD` | Catalytic accumulator reuses one restored tape across side-channel queries. |
| `E56` | `bridge` | `DORMANT_GOLD` | Full RSA decryption timing trace supports bit recovery and factorization. |
| `E57` | `bridge` | `DORMANT_GOLD` | Kocher correlation attack recovers the exponent from total decryption time. |
| `E58` | `bridge` | `DORMANT_GOLD` | Conditional-subtraction reduction leaks popcount-based timing usable by Kocher. |
| `E59` | `bridge` | `DORMANT_GOLD` | Flush+Reload on table-based RSA reads exponent bits from SMT sibling. |
| `E60` | `calibration` | `REFUTED_OR_CLOSED` | OpenSSL 3.5 constant-time exponentiation blocks the E59 table attack. |
| `E61` | `calibration` | `ACTIVE_FRONTIER` | Open stack-spy test: whether non-consttime OpenSSL leaves base^2 mod N discoverable. |
| `E62` | `bridge` | `DORMANT_GOLD` | Cross-process Flush+Reload recovers d without sharing the victim address space. |
| `E63` | `bridge` | `ACTIVE_FRONTIER` | Adaptive cosine zoom re-encodes the 50.14 oracle but loses d on a wrong mode at n=14. |
| `E64` | `bridge` | `ACTIVE_FRONTIER` | Restarted four-branch ACZ fixes E63 mode loss by pooled-likelihood selection. |
| `E65` | `calibration` | `REFUTED_OR_CLOSED` | The 20.x tools do not expose the tunable-frequency ACZ oracle interface. |
| `E66` | `calibration` | `ACTIVE_FRONTIER` | Analog audio chain realizes the cosine oracle and recovers a digital delay. |
| `E67` | `calibration` | `ACTIVE_FRONTIER` | Extends the analog ACZ to N=256 with an orientation control. |
| `E68` | `bridge` | `ACTIVE_FRONTIER` | Arithmetic-to-phase I/Q grating recovers order and factor from an FFT peak. |
| `E69` | `bridge` | `ACTIVE_FRONTIER` | Gauss-sum closed form predicts flat nontrivial coefficients for the arithmetic phase. |
| `E70` | `calibration` | `VERIFIED_BASELINE` | Resource audit confirms QPE recovery, scaling, branch restoration, and catalytic prep ledger. |
| `E71` | `bridge` | `VERIFIED_BASELINE` | Exact inverse restores the full E39 QPE state and branch fidelity. |
| `E72` | `bridge` | `ACTIVE_FRONTIER` | Tape-based phase estimation writes, reads, and uncomputes k*d mod N per query. |
| `E73` | `bridge` | `ACTIVE_FRONTIER` | Gate-level QPE runs on the catalytic tape with inverse restoration and norm checks. |
| `E74` | `bridge` | `ACTIVE_FRONTIER` | Extends tape QPE and ACZ from N=1024 to N=8192. |
| `E75` | `bridge` | `ACTIVE_FRONTIER` | Zoom grid on tape at N=65536 competes with O(N) posterior and O(N^2) gate QPE. |
| `E76` | `bridge` | `ACTIVE_FRONTIER` | Order zoom in u=1/r recovers r and factors on the tape. |
| `E77` | `bridge` | `ACTIVE_FRONTIER` | Alias-aware u grid targets the low branch and verifies r by pow. |
| `E78` | `bridge` | `ACTIVE_FRONTIER` | Multi-rung QPE on the tape reads order from FFT rungs. |
| `E79` | `bridge` | `ACTIVE_FRONTIER` | Kitaev iterative rungs extract the eigenfrequency and order on the tape. |
| `E80` | `bridge` | `ACTIVE_FRONTIER` | Unknown-order oracle uses the E39 controlled-U with no r or c input. |
| `E81` | `bridge` | `ACTIVE_FRONTIER` | Pushes the unknown-order oracle to 19-21 bit semiprimes and the tape cutoff. |
| `E82` | `bridge` | `ACTIVE_FRONTIER` | Recursive saturated tape preserves winding and digest on dirty entropy. |
| `E83` | `bridge` | `ACTIVE_FRONTIER` | Pushes the unknown-order oracle into the 24-26 bit RAM window. |
| `E84` | `bridge` | `ACTIVE_FRONTIER` | Retries 25-bit case, extends to 27-28 bits, and tests 2048-bit compression. |
| `E85` | `bridge` | `ACTIVE_FRONTIER` | Recursive power state generates 2^T amplitudes from T tape cells. |
| `E86` | `bridge` | `ACTIVE_FRONTIER` | Sampled QFT at 2048 bits combines p^2 isqrt factor and O(T) measurements. |
| `E87` | `bridge` | `REFUTED_OR_CLOSED` | Chosen-order 2048-bit sampled QFT is flawed; E90 identifies what E87 got wrong. |
| `E90` | `bridge` | `ACTIVE_FRONTIER` | Conditional sampled QFT recovers a 2047-bit order at T=4096; the phase source remains the wall and no break. |
| `E91` | `readout` | `REFUTED_OR_CLOSED` | Off-frame Schmidt-spectrum measurement of the resolved orbit is a wall measurement, not a bridge. |
| `E92` | `readout` | `REFUTED_OR_CLOSED` | Off-frame additive Gauss-sum probe measures orbit structure but does not advance the bridge. |
| `E93` | `readout` | `REFUTED_OR_CLOSED` | Conductor-N membership test cannot recover phi(N); the counting extension fails. |
| `E94` | `readout` | `REFUTED_OR_CLOSED` | Coppersmith lattice only calibrates the known-bits threshold on public data. |
| `E95` | `readout` | `REFUTED_OR_CLOSED` | ECM curve-count scaling is a classical factor-size calibration, not a break. |
| `E96` | `readout` | `REFUTED_OR_CLOSED` | Class-group 2-torsion via ambiguous forms is the cheapest route but still a wall measurement. |
| `E97` | `readout` | `REFUTED_OR_CLOSED` | Full reduced-form class-group enumeration is a classical wall measurement. |
| `E98` | `readout` | `REFUTED_OR_CLOSED` | Jacobi-symbol lattice exposes only character ambiguity; hidden chi_p and chi_q remain hidden. |
| `E99` | `readout` | `REFUTED_OR_CLOSED` | Self-seeded catalytic bootstrap is measured on the tape only as an off-frame wall test. |

## E100_E149 (48 indexed)

| ID | Frame | Status | 1-Line Finding |
| :--- | :--- | :--- | :--- |
| `E100` | `readout` | `REFUTED_OR_CLOSED` | Tape-native WalkSAT on the multiplier CNF stalls at small m; heuristic floor confirmed as a wall. |
| `E101` | `readout` | `REFUTED_OR_CLOSED` | Strengthened factoring search at m=4 cannot separate heuristic failure from CNF hardness; the m=6 wall stands. |
| `E102` | `readout` | `REFUTED_OR_CLOSED` | Self-seeded tape order search fails to recover the order r; pure wall measurement. |
| `E103` | `readout` | `REFUTED_OR_CLOSED` | Division-circuit encoding does not move the E101 m=6 factoring wall. |
| `E104` | `bridge` | `VERIFIED_BASELINE` | ACZ eigenphase c/r reconstruction recovers the order; continued-fraction bridge validated. |
| `E105` | `bridge` | `REFUTED_OR_CLOSED` | Controlled-U source with E104 reconstruction inherited the non-feedback Kitaev readout bug; superseded. |
| `E106` | `bridge` | `REFUTED_OR_CLOSED` | w=17 fits and restores but w=19-20 hit the exact 2^20 tape cutoff; readout still buggy. |
| `E107` | `bridge` | `DORMANT_GOLD` | Orbit-basis compression reaches 5.24e4x yet map=None from the Kitaev bit-convention bug; the bug is isolated exactly. |
| `E108` | `bridge` | `VERIFIED_BASELINE` | Corrected LSB-first Kitaev readout with feedback phase repairs the source readout convention. |
| `E109` | `bridge` | `VERIFIED_BASELINE` | QFT eigenstate ACZ readout at r=40940 has zero phase error and recovers factors [179,461]. |
| `E110` | `bridge` | `REFUTED_OR_CLOSED` | Sine-bit observable on the eigenstate fails (phase_err 0.327, map None); the /1> source does not recover here. |
| `E111` | `bridge` | `REFUTED_OR_CLOSED` | Semiclassical QFT as-run failed; later traced to control-reset and H-sign bugs, not a circuit-family wall. |
| `E112` | `readout` | `VERIFIED_BASELINE` | Exact QPE conditional bit probabilities establish the reference distribution for semiclassical tests. |
| `E113` | `readout` | `REFUTED_OR_CLOSED` | Per-bit p0 target does not match msb/k/none variants; best mismatch 0.3998, TV 0.684. |
| `E114` | `readout` | `REFUTED_OR_CLOSED` | Rank gap measured the post-bit work marginal, not the sequential circuit state; claim corrected by E116. |
| `E116` | `bridge` | `VERIFIED_BASELINE` | Fixed semiclassical Griffiths-Niu QFT from /1> matches qpe_distribution (TV 0.0014-0.0221) and recovers r with no r. |
| `E117` | `readout` | `REFUTED_OR_CLOSED` | E116 work state is an exact eigenbasis product after q measurements; the r-sum observable is the compression wall. |
| `E118` | `readout` | `REFUTED_OR_CLOSED` | Exact r-point observable is accurate to 2e-15 but the CRT route yields NaNs; CRT approach fails. |
| `E119` | `readout` | `REFUTED_OR_CLOSED` | Orientation-bit no-go: even sign sits at chance 0.500 while sine and complex fully orient; 50.14 encoding wall. |
| `E120` | `readout` | `REFUTED_OR_CLOSED` | In-lab FFT/SVD phase processors match the existing homodyne 50.14 result; not a new crossing. |
| `E121` | `readout` | `REFUTED_OR_CLOSED` | Sieve extends labels to n=36-62 with standard b=round(sqrt(n)); the cheap-route audit leaves no gain. |
| `E122` | `readout` | `REFUTED_OR_CLOSED` | b=2 first-label amplitude test closes the E121 lead; the label-count anomaly is explained away. |
| `E123` | `readout` | `REFUTED_OR_CLOSED` | Pairing collimation gives the amplitude-corrected sieve bound; first-label and pairing both stay classical. |
| `E124` | `readout` | `VERIFIED_BASELINE` | Physical S3 chiral PDN run exists on-host (Ryzen, 64 slots, 144 s); E121 audit claim corrected. |
| `E125` | `readout` | `REFUTED_OR_CLOSED` | Computation-signature period proposed as a new physical order readout; the line closed via E126-E128. |
| `E126` | `readout` | `REFUTED_OR_CLOSED` | Birthday-collision order readout conflates image size with description length and hits the injectivity wall. |
| `E127` | `readout` | `DORMANT_GOLD` | Full-v signature is compact despite its Omega(r) image size; timing probe corrects the E126 error. |
| `E128` | `readout` | `REFUTED_OR_CLOSED` | Full-v birthday collision loses to structured index-calculus/qs_factor across bit sizes. |
| `E129` | `readout` | `REFUTED_OR_CLOSED` | Group-algebra trace prefix hits the first-jump barrier; the order is not recoverable cheaply. |
| `E130` | `readout` | `REFUTED_OR_CLOSED` | Induced-character cycle-index estimator hits the phi barrier via the coset count. |
| `E131` | `readout` | `REFUTED_OR_CLOSED` | Character-order estimator avoids phi but requires the character table via mod-p/q discrete logs. |
| `E132` | `readout` | `REFUTED_OR_CLOSED` | Fixed-order characters constrain only the B-bounded part of r; the lcm barrier holds. |
| `E133` | `readout` | `REFUTED_OR_CLOSED` | Bounded-character smooth part is p-1 with a restricted exponent; no gain over ECM/p-1. |
| `E134` | `readout` | `VERIFIED_BASELINE` | ECM/QS/class-group head-to-head at 40-48 bits establishes the classical factor baseline ordering. |
| `E135` | `readout` | `VERIFIED_BASELINE` | ECM/QS at 52-56 bits extends the baseline and records the scaling verdict. |
| `E136` | `readout` | `VERIFIED_BASELINE` | QS/NFS ledger at 64-72 bits completes the classical factor ledger under an 80-bit cap. |
| `E137` | `bridge` | `REFUTED_OR_CLOSED` | Reduced-period route captures only the smooth part of r; the missing cofactor blocks full order recovery. |
| `E138` | `readout` | `REFUTED_OR_CLOSED` | Half-frequency fold-odd readout cannot separate the dihedral fold; candidate closed. |
| `E139` | `readout` | `REFUTED_OR_CLOSED` | Ryzen Linux port is dead (hidden control at chance); the native Phenom is the carrier. |
| `E140` | `readout` | `REFUTED_OR_CLOSED` | Real-time priority does not revive the Linux port; the E139 confound is controlled. |
| `E141` | `bridge` | `DORMANT_GOLD` | Bit-vector SMT order-finder is exact at toy size but is not a scalable order route. |
| `E142` | `bridge` | `REFUTED_OR_CLOSED` | Learned MLP order-finder fails held-out generalization; shuffled-label null confirms no signal. |
| `E144` | `readout` | `VERIFIED_BASELINE` | Phenom dual-lane PDN is live for the hidden control (0.658) while the public stays at chance. |
| `E145` | `readout` | `ACTIVE_FRONTIER` | 5x true-candidate drive raises the hidden control to 0.792; public remains null. |
| `E146` | `readout` | `ACTIVE_FRONTIER` | 16x drive keeps the hidden control live (0.792) while the public tape stays null (0.497/0.600). |
| `E147` | `readout` | `REFUTED_OR_CLOSED` | Half-frequency public tape stays null (0.512); native half hidden not established and the Wine result did not reproduce. |
| `E148` | `readout` | `REFUTED_OR_CLOSED` | Scalar public-tape re-encoding family is closed; phase channel and native bound half remain open. |
| `E149` | `readout` | `ACTIVE_FRONTIER` | Phenom 50.14 sine quadrature probes the odd fold channel as precursor to the live phase channel. |

## E150_E199 (49 indexed)

| ID | Frame | Status | 1-Line Finding |
| :--- | :--- | :--- | :--- |
| `E150` | `readout` | `REFUTED_OR_CLOSED` | Phase-locked I/Q sine is flat; no hidden signal in the lock-in phase beyond the non-significant magnitude result. |
| `E151` | `readout` | `REFUTED_OR_CLOSED` | Phase-encoded drive is live but sender-owned, so it does not carry public arithmetic phase. |
| `E152` | `readout` | `REFUTED_OR_CLOSED` | Wine half-carrier 0.965 is a compatibility artifact and does not reproduce natively. |
| `E153` | `readout` | `REFUTED_OR_CLOSED` | Native half and candidate controls sit at or below null, so there is no native half carrier. |
| `E154` | `calibration` | `VERIFIED_BASELINE` | Analog cosine oracle is calibrated at N=1024 on the E40 chain. |
| `E155` | `calibration` | `VERIFIED_BASELINE` | Cosine oracle survives the 4x scale to N=4096 with the larger delay range. |
| `E156` | `bridge` | `VERIFIED_BASELINE` | Compressed orbit QPE resolves small-order factors and serves as the full-orbit control. |
| `E157` | `bridge` | `REFUTED_OR_CLOSED` | Blind phase-source sampling needs at least r control/sample states, closing the shortcut. |
| `E158` | `bridge` | `REFUTED_OR_CLOSED` | Fixed-budget public preparation cannot supply the random-base phase source. |
| `E159` | `readout` | `REFUTED_OR_CLOSED` | Native arithmetic phase drive is indistinguishable from a random phase null at the receiver. |
| `E160` | `bridge` | `REFUTED_OR_CLOSED` | Continuous-value carrier phase fails to encode the arithmetic phase. |
| `E161` | `bridge` | `REFUTED_OR_CLOSED` | Popcount-parity carrier phase fails to encode the arithmetic phase. |
| `E162` | `bridge` | `REFUTED_OR_CLOSED` | Modular-inverse relation phase fails to encode the arithmetic phase. |
| `E163` | `bridge` | `REFUTED_OR_CLOSED` | Fold/coset relation phase fails to encode the arithmetic phase. |
| `E164` | `readout` | `REFUTED_OR_CLOSED` | Operand-pattern rotation carrier is sender-owned, closing the E151 pattern route. |
| `E165` | `readout` | `REFUTED_OR_CLOSED` | Cache/address arithmetic pattern shows no signal beyond the random-address null. |
| `E166` | `readout` | `REFUTED_OR_CLOSED` | Audio chain is live but the naive phase tape drifts, so the write-invert-restore read fails. |
| `E167` | `readout` | `REFUTED_OR_CLOSED` | Dual-reference drift correction fails at 1 kHz / 0.15 s cells. |
| `E168` | `readout` | `REFUTED_OR_CLOSED` | Long-cell and time-reversed tape variants do not pass the absolute audio read. |
| `E169` | `readout` | `VERIFIED_BASELINE` | Single 500 Hz tone per capture passes the flat-read gate with an in-window reference. |
| `E170` | `bridge` | `VERIFIED_BASELINE` | First FM sideband pair reads supplied phases, establishing the sideband tape. |
| `E172` | `bridge` | `VERIFIED_BASELINE` | Depth-2 pair reads the public arithmetic phase but is redundant for a mod-pi phase. |
| `E173` | `bridge` | `REFUTED_OR_CLOSED` | Symmetric sideband difference folds phase modulo pi, so the odd pair does not resolve the fold. |
| `E174` | `bridge` | `VERIFIED_BASELINE` | Odd harmonic selection picks the fold but does not choose a preferred representative. |
| `E175` | `bridge` | `DORMANT_GOLD` | Clocked small-N modular recurrence cell works as a carrier probe, not the programme. |
| `E176` | `bridge` | `REFUTED_OR_CLOSED` | Tape capacity is far short of the ~2^2038 control/sample needed for a random base. |
| `E177` | `bridge` | `VERIFIED_BASELINE` | One dihedral coset is at chance while the collected slope is information-cheap. |
| `E178` | `bridge` | `REFUTED_OR_CLOSED` | Poly-budget candidate search on the tape is compute-hard for the dihedral wall. |
| `E179` | `bridge` | `REFUTED_OR_CLOSED` | N-candidate relaxation closes without recovering the dihedral slope. |
| `E180` | `bridge` | `REFUTED_OR_CLOSED` | 50.14 fixed-point scan closes the forward route on the Python tape. |
| `E181` | `bridge` | `VERIFIED_BASELINE` | Tape and 50.14 map run in a QEMU guest with SHA-256 restoration. |
| `E182` | `bridge` | `VERIFIED_BASELINE` | qemu_phase_tape device holds N phase cells and N public correlation scores. |
| `E183` | `bridge` | `REFUTED_OR_CLOSED` | Score bias dominates the coupled EBM, so the random-coupling null also fires. |
| `E184` | `bridge` | `REFUTED_OR_CLOSED` | Weak-bias EBM still fails to separate the public coupling from the random null. |
| `E185` | `bridge` | `REFUTED_OR_CLOSED` | CXL-class computational-memory EBM tape hits the same capacity and null limits. |
| `E186` | `bridge` | `REFUTED_OR_CLOSED` | Factored and sparse coupling still fail against the random-sign sparse null. |
| `E187` | `bridge` | `REFUTED_OR_CLOSED` | Orientation is absent from the public amplitude and factor tables. |
| `E188` | `bridge` | `VERIFIED_BASELINE` | Phase-winding readout is live but the public scan supplies only +d, not the signed ramp. |
| `E189` | `bridge` | `REFUTED_OR_CLOSED` | Public algebraic preparation carries no orientation information. |
| `E190` | `bridge` | `REFUTED_OR_CLOSED` | Secret oracle is the only source of the signed ramp; the public information boundary closes. |
| `E191` | `bridge` | `REFUTED_OR_CLOSED` | Signed-ramp no-go holds for both forward and backward 50.14 fixed points. |
| `E192` | `bridge` | `REFUTED_OR_CLOSED` | Closure theorem: no public channel escapes; only a secret oracle would. |
| `E193` | `bridge` | `REFUTED_OR_CLOSED` | Native amplitude is at chance and native phase is the sender label at 0.98. |
| `E194` | `bridge` | `REFUTED_OR_CLOSED` | End-to-end native phase oracle just passes the sender label into QEMU mode 7. |
| `E195` | `readout` | `REFUTED_OR_CLOSED` | Operand-dependent PDN magnitude FFT shows no orbit peak beyond null. |
| `E196` | `readout` | `REFUTED_OR_CLOSED` | DRAM row-buffer and branch-predictor timing show no orbit signal. |
| `E197` | `readout` | `REFUTED_OR_CLOSED` | Poly(log N) branch-pattern timing resolves no usable orbit bin. |
| `E198` | `readout` | `REFUTED_OR_CLOSED` | TLB and page-table-walk timing show no orbit signal; the physical channel set is exhausted. |
| `E199` | `bridge` | `ACTIVE_FRONTIER` | Higher-order lift at the public/hidden boundary is the remaining open candidate. |

## E200_E235 (35 indexed)

| ID | Frame | Status | 1-Line Finding |
| :--- | :--- | :--- | :--- |
| `E200` | `bridge` | `ACTIVE_FRONTIER` | Quadrature sign orientation is the last untested public feature; the public-source boundary remains open. |
| `E201` | `readout` | `REFUTED_OR_CLOSED` | BTB timing resolves an FFT bin only; no family is carried. |
| `E202` | `readout` | `REFUTED_OR_CLOSED` | Prefetcher timing resolves an FFT bin only; no family is carried. |
| `E203` | `readout` | `REFUTED_OR_CLOSED` | Store-buffer timing resolves an FFT bin only; no family is carried. |
| `E204` | `readout` | `REFUTED_OR_CLOSED` | Return-stack timing resolves an FFT bin only; no family is carried. |
| `E205` | `readout` | `REFUTED_OR_CLOSED` | Poly(log N) RSB compression resolves an FFT bin only; no family is carried. |
| `E206` | `readout` | `REFUTED_OR_CLOSED` | RSB high-bit compression resolves an FFT bin only; no family is carried. |
| `E207` | `readout` | `REFUTED_OR_CLOSED` | Uop-cache loop-stream timing resolves an FFT bin only; no family is carried. |
| `E208` | `readout` | `REFUTED_OR_CLOSED` | RSB middle-slice compression resolves an FFT bin only; no family is carried. |
| `E209` | `readout` | `REFUTED_OR_CLOSED` | RSB odd-bit slice compression resolves an FFT bin only; no family is carried. |
| `E210` | `readout` | `REFUTED_OR_CLOSED` | RSB even-bit slice compression resolves an FFT bin only; no family is carried. |
| `E211` | `bridge` | `VERIFIED_BASELINE` | Device-native modular exponentiation for order finding is verified on the QEMU carrier. |
| `E212` | `bridge` | `VERIFIED_BASELINE` | Dense statevector QPE scaling establishes the statevector wall. |
| `E213` | `bridge` | `VERIFIED_BASELINE` | Exact sparse marginal QPE works beyond the dense statevector wall. |
| `E214` | `bridge` | `DORMANT_GOLD` | Sparse QPE reaches 36/39 qubits; RSA-2048 still needs 4098 logical qubits. |
| `E215` | `bridge` | `DORMANT_GOLD` | 45-qubit QPE runs on the catalytic tape; no general RSA break. |
| `E217` | `bridge` | `DORMANT_GOLD` | 48-qubit packed nested tape QPE runs; no general RSA break. |
| `E218` | `readout` | `REFUTED_OR_CLOSED` | Kloosterman pre-fold channel yields a matched-filter statistic only. |
| `E219` | `bridge` | `VERIFIED_BASELINE` | Griffiths-Niu semi-classical QPE is verified with O(2^n) work space. |
| `E220` | `bridge` | `DORMANT_GOLD` | 2-array Griffiths-Niu QPE reports 84/90-qubit real semiprimes; no general break. |
| `E221` | `readout` | `REFUTED_OR_CLOSED` | Adelic product-formula pilot yields 0/8 usable short rows. |
| `E222` | `readout` | `REFUTED_OR_CLOSED` | EH smooth-divisor recovery returns zero at n=32/48/64. |
| `E223` | `readout` | `REFUTED_OR_CLOSED` | Exact Gaussian-CVP short-DLP postprocessor gives no quantum gain. |
| `E224` | `readout` | `VERIFIED_BASELINE` | Two-phase Griffiths-Niu loop factors small semiprimes; single-shot rate only. |
| `E225` | `readout` | `VERIFIED_BASELINE` | Windowed k=5 multiplier is exact at n=64/256/2048; cost model only. |
| `E226` | `readout` | `VERIFIED_BASELINE` | Gate-level modular doubling is exact with a 2n CCX plus 4n CNOT decomposition. |
| `E227` | `readout` | `VERIFIED_BASELINE` | Lazy reduction is exact at n=64/256/2048 within the stated bound. |
| `E228` | `readout` | `REFUTED_OR_CLOSED` | 2n+2 tape layout lacks workspace for lazy reduction without in-place synthesis. |
| `E229` | `readout` | `VERIFIED_BASELINE` | Gate-level lazy reduction is implemented and CCX-counted. |
| `E230` | `readout` | `VERIFIED_BASELINE` | Bit-level short-DLP trajectory is exact at n=16/32; cost is extrapolated. |
| `E231` | `readout` | `VERIFIED_BASELINE` | C windowed k=5 lazy multiplier matches big integers at n=2048. |
| `E232` | `readout` | `REFUTED_OR_CLOSED` | QROM load cost erases the /5 gate budget. |
| `E233` | `readout` | `VERIFIED_BASELINE` | QROM cost split into CCX plus CNOT shows the load dominates. |
| `E234` | `readout` | `VERIFIED_BASELINE` | Gate-level k=4 QROM multiplier is exact at n=16/32 with CCX/CNOT counts. |
| `E235` | `readout` | `ACTIVE_FRONTIER` | Surface-code CNOT-load budget is under at p<=1e-3 and over at p=2e-3. |
