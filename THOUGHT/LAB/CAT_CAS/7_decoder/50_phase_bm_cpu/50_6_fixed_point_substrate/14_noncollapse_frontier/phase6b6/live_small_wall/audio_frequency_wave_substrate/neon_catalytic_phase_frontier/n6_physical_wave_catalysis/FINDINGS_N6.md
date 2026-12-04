# Stage N6 Findings: Physical Wave Transposition of Catalytic Roots-of-Unity Phase Computing toward M272 / SILICON_PHONONIC_TARGET

**Status:** `VERIFIED_PHYSICS_SIMULATION_ONLY`
**Claim Ceiling:** `EXACT_PHYSICS_SIMULATION_AND_THEORY_ONLY__NO_LIVE_AUDIO_OR_SILICON_HARDWARE_EXECUTION__NO_M272_ENROLLMENT_OR_PHYSICAL_CERTIFICATE`
**Hardware Touched:** `false` (zero live audio playback/recording; exact C `-O3` and Python/NumPy/SciPy physics simulations only)
**Verification Gates:** `8 / 8 PASSED` (`evidence_n6.json` strictly RFC 8259 compliant, `525,152` bytes)

---

## 1. Executive Summary

Stage N6 transposes our discrete catalytic roots-of-unity protocols (Catalytic Phase-DFT and Cook-Mertz catalytic TreeEval) onto continuous $S^1 = \mathbb{R} / 2\pi\mathbb{Z}$ physical wave carriers subject to realistic phase noise $\sigma_\phi \in \{0, 10^{-6}, 10^{-5}, 10^{-4}, 10^{-3}, 10^{-2}, 0.035, 0.103\}\text{ rad}$ and per-stage dissipation $\gamma \in \{0, 10^{-4}, 10^{-3}, 10^{-2}\}$, anchored explicitly to the lab's measured desk carriers (`hw:2,0` 60 Hz mains at `0.103 rad` from `PHASE_CARRIER_SURVEY.md`, E170 FM sideband at `0.035 rad` from `REPORT_E170_FM_SIDEBAND_TAPE.md`, P0 quartz FC-135 planning $Q = 20{,}408\text{--}28{,}571$ from `P0_CARRIER_AND_ACCESS_SELECTION.md`) down to silicon MEMS, phononic-crystal, and optomechanical floors (`1e-4..1e-6 rad`).

Five core quantitative results are established:

1. **Exact Catalytic Noise-Penalty Law (Part A.1, Linear Wave DFT):**
   In the serial 7-step continuous-$S^1$ Catalytic Phase-DFT on a unit-modulus dirty carrier ($\|\tau_0\| = \|x\|$, depth $L = \log_2 N$), per-mode complex error obeys exact closed-form laws verified to `< 5.1%` Monte Carlo agreement across all $(N, \sigma_\phi)$:
   - Matched clean no-catalyst butterfly baseline: $\text{MSE}_{\text{clean}} = 2(1 - e^{-L\sigma_\phi^2/2}) \approx L\sigma_\phi^2$
   - Serial 7-step catalytic output: $\text{MSE}_{\text{out}} = 2(1 - e^{-L\sigma_\phi^2/2}) + 2(1 - e^{-L\sigma_\phi^2}) \approx 3 L \sigma_\phi^2$ (exact $10\log_{10}(3) = 4.77\text{ dB}$ SNR penalty)
   - Serial 7-step carrier restoration: $\text{MSE}_{\text{rest}} = 2(1 - e^{-2L\sigma_\phi^2}) + 2(1 - e^{-L\sigma_\phi^2}) \approx 6 L \sigma_\phi^2$
   - Uncompensated passive loss ($\gamma > 0$) leaks $(e^{-\gamma L} - e^{-3\gamma L}) U_F(\tau_0)$ into the output, degrading $N=256$ SNR at $\sigma_\phi = 10^{-4}$ from `66.19 dB` ($\gamma=0$) to `35.09 dB` ($\gamma=10^{-3}$) and `16.09 dB` ($\gamma=10^{-2}$).

2. **Logarithmic vs Polynomial Readout Threshold Bifurcation (Part A.1b):**
   - For fixed-constellation unitary $Q$-ary phase readout ($Q=2$ antipodal $0/\pi$, $Q=4$, $Q=16$), the noise threshold $\sigma_\phi^*(N)$ decays only logarithmically as $1/\sqrt{\log_2 N \cdot \ln N}$: at $N=4096$, $\sigma_\phi^*(Q=2) = 0.05715\text{ rad}$ (`0.09833 rad` with FEC at $\text{SER} \le 1\%$), $\sigma_\phi^*(Q=4) = 0.03748\text{ rad}$, $\sigma_\phi^*(Q=16) = 0.009514\text{ rad}$.
   - For exact unnormalized integer-grid DFT rounding ($|F_N(x) - \hat{F}_N(x)|_\infty < 0.5$), the threshold decays polynomially from `1.565e-2 rad` ($N=16$) to **`3.61e-4 rad`** ($N=4096$), placing large-$N$ exact arithmetic strictly in silicon MEMS/phononic territory (`<= 1e-4 rad`) and ruling out both 60 Hz mains (`0.103 rad`) and E170 FM audio (`0.035 rad`).

3. **Nonlinear Stability Phase Transition & Active $S^1$ Limit-Cycle Stabilization in Cook-Mertz TreeEval (Part A.2):**
   - In an unclamped passive linear cavity executing recursive degree-2 ($M=3$) Cook-Mertz TreeEval over height $h=1\dots 6$ ($(4M)^h = 12^h$ leaf calls, up to `2,985,984` calls at $h=6$), the reused bottom dirty carrier $(A_1, B_1)$ executes an amplitude random walk scaling as $\sqrt{12}^{h-1}\sigma_\phi$. Once $|A_1| \gtrsim O(1)$, quadratic gates trigger a doubly-exponential runaway ($\epsilon \sim (\sqrt{12}^{h-1}\sigma_\phi)^{2^{h-1}}$), driving $\sigma_\phi^*(h)$ down exponentially from `0.233 rad` ($h=1$) to `2.61e-3 rad` ($h=6$).
   - Confining the dirty resonators to an **active $S^1$ limit cycle** ($|A_\ell| = |B_\ell| = 1$, phase $\theta_\ell \in S^1$ completely free with zero phase reset) **completely eliminates the quadratic runaway**: output readout threshold stabilizes above **`0.115 rad` even at $h=6$** (`100%` bit accuracy at `0.035 rad` and `0.103 rad`, a `52x` threshold expansion at $h=6$), while dirty-carrier phase restoration of the bottom carrier still strictly obeys $\sim \sqrt{12}^{h-1}\sigma_\phi$ (requiring $\sigma_\phi \lesssim 10^{-5}\text{ rad}$ at $h=6$).

4. **Instance-Coupled Twin-Arm $\pi$-Antipodal Interferometer + Physical Phase-Conjugate Mirror (Part B, Solving `ARITHMETIC_LOCUS.md`):**
   - Raw input $x$ drives local push-pull modulators ONLY (zero host DFT). A passive coupled-resonator butterfly mesh $\mathcal{M}_{\text{fwd}}$ physically computes $U_F(x)$ by wave interference; a $\pi$-antipodal $50/50$ hybrid cancels $U_F(\tau_0)$ at the dark detector while routing pure $U_F(\tau_0)$ to a physical DFWM Phase-Conjugate Mirror (PCM) returning through the exact same Lorentz-reciprocal mesh $\mathcal{M}_{\text{fwd}}^T$.
   - **Zero catalytic SNR penalty:** Dark-port variance is $\text{MSE}_{\text{dark}} = L\sigma_{\text{diff}}^2$, matching the clean no-catalyst butterfly to `0.00 dB` (`70.95 dB` vs `70.94 dB` at $N=256, \sigma=10^{-4}$) and beating serial 7-step catalysis by `4.77 dB` (`3x` lower output noise, `3x` lower restoration noise).
   - **Exact passive-loss phase immunity:** Because both arms traverse one identical pass $e^{-\gamma L}$, uncompensated passive loss leaks zero dirty carrier into the dark port (`darkPhRMS = 2.08e-4 rad` unchanged from $\gamma=0$ to $\gamma=10^{-2}$).
   - **Exact Lorentz-Reciprocal PCM Static-Error Self-Healing:** Because $\mathcal{M}_{\text{fwd}}^T \mathcal{M}_{\text{fwd}}^* = (\mathcal{M}_{\text{fwd}}^\dagger \mathcal{M}_{\text{fwd}})^* = I$, PCM backward return cancels 100% of arbitrary static chip fabrication phase errors (verified up to $\sigma_{\text{fab}} = 0.25\text{ rad}$ to Frobenius error `9.64e-15`, vs `11.27` for an ordinary mirror).
   - **Common-Mode Rejection (CMRR):** Under full `0.103 rad` 60 Hz mains global drift, differential arm matching at $\sigma_{\text{diff}} = 10^{-4}\text{ rad}$ preserves `71.00 dB` dark-port SNR, `74.01 dB` dirty-carrier suppression, and `67.91 dB` PCM restoration SNR.

5. **Exact Phase-QEMU V13 / M272 Statistical & Hardware Enrollment Boundary (Part B.3):**
   - Under the V13/M272 Bonferroni-TOST ($\pm 80\text{ mrad}$) + exact Clopper-Pearson ($p_{\text{LB}} \ge 0.65$ within $40\text{ mrad}$, $\alpha_{\text{fam}} = 0.05$) contract at $N=256$:
     - Desk 60 Hz mains (`0.103 rad`), E170 FM audio (`0.035 rad`), and loose bench piezo (`1e-2 rad`) achieve **`0.0%` power** on the 3-endpoint M272 catalytic family.
     - **P0 Quartz FC-135 (`1e-3 rad`)**, **Silicon MEMS (`1e-4 rad`)**, and **Silicon Phononic/Optomechanical (`1e-5 rad`)** achieve **`100.0%` familywise power** with **`100.00%` rejection (`0.00%` false-pass rate)** on all three mandatory adversarial controls across `1,500` simulated blind campaigns each.
     - Sample size $n = 12$ requires `12/12` successes (zero outlier tolerance); **`n = 24` per endpoint** (`k_min = 22/24`) is the recommended minimum enrollment size for M272 behind Phase-QEMU V13/V14.

---

## 2. Part A.1: Continuous-$S^1$ Catalytic Phase-DFT Noise & Dissipation Analysis

### 2.1 Output SNR, Catalytic Penalty, and Carrier Restoration ($\gamma = 0$)

| $N$ ($L$) | $\sigma_\phi$ (rad) | Physical Anchor | Cat SNR (dB) | Clean SNR (dB) | Penalty (dB) | Out RMS | Out Max | Rest RMS | Rest Fid ($\text{Re}$) | Q2 BLER | Q4 BLER | INT BLER |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 (4) | `0` | Ideal lossless | `300.00` | `300.00` | `0.00` | `7.95e-16` | `1.46e-15` | `1.24e-15` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 16 (4) | `1e-4` | Si MEMS | `69.45` | `74.39` | `4.94` | `3.37e-4` | `6.35e-4` | `4.79e-4` | `0.999992` | `0.00` | `0.00` | `0.00` |
| 16 (4) | `0.035` | E170 FM | `18.21` | `23.39` | `5.18` | `1.23e-1` | `2.33e-1` | `1.66e-1` | `0.991734` | `0.00` | `0.00` | `0.96` |
| 16 (4) | `0.103` | HDA 60 Hz | `8.60` | `13.28` | `4.68` | `3.72e-1` | `7.25e-1` | `5.16e-1` | `0.911944` | `0.02` | `0.25` | `1.00` |
| 256 (8) | `0` | Ideal lossless | `295.69` | `298.67` | `2.98` | `1.64e-15` | `3.81e-15` | `2.57e-15` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 256 (8) | `1e-6` | Optomech/PIC | `106.25` | `110.94` | `4.69` | `4.87e-6` | `1.30e-5` | `6.90e-6` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 256 (8) | `1e-4` | Si MEMS | `66.19` | `70.94` | `4.75` | `4.91e-4` | `1.37e-3` | `6.97e-4` | `0.999999` | `0.00` | `0.00` | `0.00` |
| 256 (8) | `1e-3` | P0 Quartz | `46.31` | `51.01` | `4.71` | `4.84e-3` | `1.27e-2` | `6.87e-3` | `0.999970` | `0.00` | `0.00` | `0.00` |
| 256 (8) | `1e-2` | Bench piezo | `26.20` | `30.97` | `4.77` | `4.90e-2` | `1.29e-1` | `7.00e-2` | `0.997953` | `0.00` | `0.00` | `1.00` |
| 256 (8) | `0.035` | E170 FM | `15.37` | `20.11` | `4.73` | `1.70e-1` | `4.55e-1` | `2.41e-1` | `0.980313` | `0.00` | `0.00` | `1.00` |
| 256 (8) | `0.103` | HDA 60 Hz | `6.06` | `10.81` | `4.75` | `4.98e-1` | `1.29e+0` | `6.90e-1` | `0.841177` | `0.71` | `1.00` | `1.00` |
| 4096 (12) | `0` | Ideal lossless | `292.31` | `295.36` | `3.05` | `2.42e-15` | `6.66e-15` | `3.80e-15` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 4096 (12) | `1e-6` | Optomech/PIC | `104.43` | `109.17` | `4.73` | `6.00e-6` | `1.95e-5` | `8.45e-6` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 4096 (12) | `1e-5` | Si Phononic | `84.44` | `89.21` | `4.76` | `6.00e-5` | `1.86e-4` | `8.49e-5` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 4096 (12) | `1e-4` | Si MEMS | `64.43` | `69.21` | `4.78` | `6.00e-4` | `1.97e-3` | `8.46e-4` | `1.000000` | `0.00` | `0.00` | `0.00` |
| 4096 (12) | `1e-3` | P0 Quartz | `44.45` | `49.21` | `4.76` | `5.99e-3` | `1.92e-2` | `8.45e-3` | `0.999978` | `0.00` | `0.00` | `1.00` |
| 4096 (12) | `1e-2` | Bench piezo | `24.40` | `29.23` | `4.83` | `6.02e-2` | `1.95e-1` | `8.54e-2` | `0.997617` | `0.00` | `0.00` | `1.00` |
| 4096 (12) | `0.035` | E170 FM | `13.57` | `18.32` | `4.75` | `2.10e-1` | `6.47e-1` | `2.96e-1` | `0.970977` | `0.00` | `0.06` | `1.00` |
| 4096 (12) | `0.103` | HDA 60 Hz | `4.42` | `9.10` | `4.68` | `6.01e-1` | `1.90e+0` | `8.32e-1` | `0.772157` | `1.00` | `1.00` | `1.00` |

### 2.2 Dissipation ($\gamma$) Impact in Serial 7-Step DFT ($N = 256$, $\sigma_\phi = 10^{-4}\text{ rad}$)

| Mode | $\gamma$ | Cat SNR (dB) | Out RMS | Rest RMS | Rest Fid ($\text{Re}$) | Mechanism |
|---|---:|---:|---:|---:|---:|---|
| Passive uncompensated | `0` | `66.19` | `4.905e-4` | `6.968e-4` | `0.999999` | Phase-noise limited |
| Passive uncompensated | `1e-4` | `54.62` | `1.857e-3` | `3.650e-3` | `0.996791` | 1-pass vs 3-pass dirty mismatch $\approx \sqrt{5}\gamma L$ |
| Passive uncompensated | `1e-3` | `35.09` | `1.760e-2` | `3.516e-2` | `0.968633` | Dirty mismatch dominates by $36\times$ |
| Passive uncompensated | `1e-2` | `16.09` | `1.569e-1` | `3.116e-1` | `0.725675` | Severe dirty leakage & 4-pass carrier decay |
| Gain-balanced ($e^{+\gamma L}$/pass) | `1e-4..1e-2` | `66.22` | `4.888e-4` | `6.949e-4` | `1.000000` | Mean attenuation cancelled; phase-noise limited |

### 2.3 Exact Phase-Noise Thresholds $\sigma_\phi^*(N)$ ($\gamma = 0$, 95% Block Exact / 1% FEC SER)

| $N$ | $L = \log_2 N$ | $\sigma_\phi^*(Q=2\text{ exact})$ | $\sigma_\phi^*(Q=2\text{ FEC})$ | $\sigma_\phi^*(Q=4\text{ exact})$ | $\sigma_\phi^*(Q=16\text{ exact})$ | $\sigma_\phi^*(\text{INT grid})$ |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4 | `0.11773` | `0.17113` | `0.08373` | `0.022522` | `0.015652` |
| 32 | 5 | `0.11798` | `0.15447` | `0.07258` | `0.019259` | `0.008351` |
| 64 | 6 | `0.09915` | `0.13658` | `0.06146` | `0.016980` | `0.005235` |
| 128 | 7 | `0.08169` | `0.12999` | `0.05331` | `0.015524` | `0.003399` |
| 256 | 8 | `0.07241` | `0.11991` | `0.04866` | `0.012847` | `0.002096` |
| 512 | 9 | `0.06639` | `0.11448` | `0.04593` | `0.012519` | `0.001411` |
| 1024 | 10 | `0.06392` | `0.10845` | `0.04491` | `0.011597` | `0.000868` |
| 2048 | 11 | `0.06220` | `0.10400` | `0.04026` | `0.010735` | `0.000608` |
| 4096 | 12 | `0.05715` | `0.09833` | `0.03748` | `0.009514` | `0.000361` |

### 2.4 Multi-Generation Reuse on ONE Persistent Dirty Carrier ($N = 256$, $G = 50$, Zero Resets)

| Architecture | $\sigma_\phi$ (rad) | Gen-1 SNR (dB) | Gen-10 SNR (dB) | Gen-10 Drift | Gen-50 SNR (dB) | Gen-50 Drift | Gen-50 Fid | Gen-50 SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Serial 7-Step | `0` | `295.82` | `295.75` | `2.25e-14` | `295.86` | `1.11e-13` | `1.00000` | **EXACT** |
| Serial 7-Step | `1e-4` | `65.79` | `65.74` | `2.29e-3` | `65.65` | `4.60e-3` | `1.00002` | DRIFTED |
| Serial 7-Step | `1e-3` | `46.40` | `45.43` | `2.22e-2` | `45.77` | `4.80e-2` | `0.99799` | DRIFTED |
| Serial 7-Step | `0.035` | `15.41` | `14.42` | `7.32e-1` | `12.51` | `1.50e+0` | `0.41087` | DRIFTED |
| Serial 7-Step | `0.103` | `5.86` | `2.89` | `1.89e+0` | `-1.30` | `3.09e+0` | `-0.04370` | DRIFTED |
| Twin-Arm PCM | `0` | `297.61` | `297.62` | `1.26e-14` | `297.59` | `6.29e-14` | `1.00000` | **EXACT** |
| Twin-Arm PCM | `1e-4` | `71.58` | `71.32` | `1.38e-3` | `71.06` | `2.84e-3` | `0.99997` | DRIFTED |
| Twin-Arm PCM | `1e-3` | `50.39` | `50.67` | `1.29e-2` | `50.98` | `2.86e-2` | `0.99854` | DRIFTED |
| Twin-Arm PCM | `0.035` | `19.85` | `20.22` | `4.49e-1` | `20.09` | `9.16e-1` | `0.58412` | DRIFTED |
| Twin-Arm PCM | `0.103` | `11.03` | `10.73` | `1.09e+0` | `10.46` | `1.43e+0` | `0.05622` | DRIFTED |

Carrier drift obeys the diffusive random-walk law $\text{drift}(G) \approx \sigma_\phi \sqrt{c \cdot G \cdot L}$ ($c=6$ serial, $c=2$ twin-arm PCM), defining the continuous-wave catalytic carrier lifetime $G_{\max}(\epsilon) \approx \epsilon^2 / (c L \sigma_\phi^2)$ before phase-locking refresh is required. At silicon MEMS noise ($\sigma_\phi = 10^{-4}\text{ rad}, N=256$), Twin-Arm PCM maintains carrier drift `< 0.01 rad` for **`G_max ~ 625` generations** without reset.

---

## 3. Part A.2: Continuous-$S^1$ Cook-Mertz $M$-th Roots-of-Unity TreeEval ($h = 1 \dots 6$)

Universal alternating degree-2 quadratic Boolean gates (`NAND/NOR/AND/OR` containing full $u^2, v^2, u v, u, v$ terms on $\{-1, +1\} \subset S^1$, requiring $M = 3$, $\omega_3 = e^{2\pi i / 3}$) plus degree-3 cubic gates (requiring $M = 4$, $\omega_4 = i$) were evaluated across $h = 1 \dots 6$ (up to `2,985,984` leaf calls at $h=6$).

### 3.1 Passive Linear Cavity vs Active $S^1$ Limit-Cycle Oscillator ($\gamma = 0$)

| $h$ | Leaf Calls $(4M)^h$ | $\sigma_\phi^*$ Passive Linear (rad) | $\sigma_\phi^*$ Active $S^1$ Limit-Cycle (rad) | $\sigma=10^{-4}$ Passive SNR / Bot Drift | $\sigma=10^{-2}$ Passive SNR / BitAcc | $\sigma=10^{-2}$ Limit-Cycle SNR / BitAcc | $\sigma=0.035$ Limit-Cycle SNR / BitAcc |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `12` | `2.331e-1` | `2.254e-1` | `76.4 dB` / `2.85e-4` | `36.7 dB` / `1.00` | `35.8 dB` / `1.00` | `24.8 dB` / `1.00` |
| 2 | `144` | `1.181e-1` | `1.846e-1` | `73.7 dB` / `1.10e-3` | `35.0 dB` / `1.00` | `35.0 dB` / `1.00` | `22.0 dB` / `1.00` |
| 3 | `1,728` | `6.598e-2` | `1.474e-1` | `73.6 dB` / `3.76e-3` | `31.0 dB` / `1.00` | `31.9 dB` / `1.00` | `23.1 dB` / `1.00` |
| 4 | `20,736` | `2.277e-2` | `1.350e-1` | `71.3 dB` / `1.32e-2` | `28.1 dB` / `1.00` | `31.8 dB` / `1.00` | `21.8 dB` / `1.00` |
| 5 | `248,832` | `7.796e-3` | `1.146e-1` | `67.6 dB` / `3.53e-2` | **`-66.6 dB`** / `1.00` (runaway) | `32.6 dB` / `1.00` | `21.5 dB` / `1.00` |
| 6 | `2,985,984` | `2.613e-3` | `1.354e-1` | `71.8 dB` / `1.06e-1` | **`-1063.6 dB`** / `0.40` (`1.5e53`) | `35.6 dB` / `1.00` | `19.8 dB` / `1.00` |

**Physical Obstruction & Mechanism Found:**
1. **Unclamped Linear Cavity Runaway:** Bottom-level dirty carriers $(A_1, B_1)$ are reused $12^{h-1}$ times during a single height-$h$ evaluation, producing random-walk drift scaling precisely as $\sqrt{12}^{h-1}\sigma_\phi \approx 3.464^{h-1}\sigma_\phi$ (`2.85e-4 -> 1.10e-3 -> 3.76e-3 -> 1.32e-2 -> 3.53e-2 -> 1.06e-1` at $\sigma_\phi = 10^{-4}$). Once $|A_1| \gtrsim 1$, recursive composition of quadratic gates amplifies errors doubly exponentially ($\sim 10^{53}$ at $h=6, \sigma=10^{-2}$; float64 overflow at $\sigma=0.103$).
2. **Active $S^1$ Limit-Cycle Bifurcation:** Self-sustained oscillators clamped to $|A_\ell|=|B_\ell|=1$ with completely free phase $\theta_\ell \in S^1$ prevent amplitude runaway because Cook-Mertz cancellation is invariant to arbitrary phase diffusion on $S^1$. Output SNR stays `19.8 dB` at $h=6, \sigma=0.035$ and `15.8 dB` at $h=6, \sigma=0.103$ (`100%` bit accuracy). However, **true catalytic restoration of the bottom dirty carrier phase** still requires $\sqrt{12}^{h-1}\sigma_\phi \ll 1$, imposing $\sigma_\phi \le 10^{-5}\text{ rad}$ at $h=6$.
3. **Passive Dissipation Wall in Recursive Cook-Mertz:** At $h=3, \sigma=10^{-4}$, passive uncompensated loss degrades bottom-carrier fidelity from `0.99991` ($\gamma=0$) to `0.9579` ($\gamma=10^{-4}$), `0.6492` ($\gamma=10^{-3}$), and `0.0133` ($\gamma=10^{-2}$), whereas active limit-cycle amplitude stabilization preserves `fidBot = 0.999996` across all $\gamma \in [0, 10^{-2}]$ while limiting output error to single-window loss imbalance (`3.5e-4` at $\gamma=10^{-4}$, `3.1e-3` at $\gamma=10^{-3}$).
4. **Cook-Mertz Multi-Gen Reuse ($h=3, G=20$, zero resets):** Exact SHA-256 bit restoration at $\sigma=0$ (`restBot = 1.99e-12`, `SNR = 300.0 dB`); `100%` bit accuracy across all 20 generations up to $\sigma = 10^{-2}$ (`restBot = 1.13e-2` at $\sigma = 10^{-4}$).

---

## 4. Mandatory Adversarial Controls Summary (Part A & Part B)

| Domain | Control | Output SNR (dB) | Out RMS | Rest RMS | Rest Fid ($\text{Re}$) | Verdict |
|---|---|---:|---:|---:|---:|---|
| DFT ($N=256$) | `NOMINAL_LOSSLESS_SHA256` ($\sigma=0$) | `295.74` | `1.63e-15` | `2.55e-15` | `1.000000` | PASS (exact SHA-256) |
| DFT ($N=256$) | `NOMINAL_SILICON_1E4` ($\sigma=10^{-4}$) | `66.26` | `4.86e-4` | `6.91e-4` | `1.000000` | PASS |
| DFT ($N=256$) | `M257_DROP_MID_INVERSE` (drop Step 3 IFFT) | **`-3.01`** | `1.415` | `1.415` | `-0.001016` | **CAUGHT** (Q2 BLER `1.00`) |
| DFT ($N=256$) | `M257_DROP_FINAL_RESTORE` (drop Step 7) | `66.11` | `4.95e-4` | **`1.734`** | **`0.002737`** | **CAUGHT** (carrier destroyed) |
| DFT ($N=256$) | `DIRTY_TAPE_TAMPER_PI_4` (kick $\tau[0]$) | **`26.41`** | `4.78e-2` | `4.78e-2` | `0.998852` | **CAUGHT** (`-39.8 dB` drop) |
| DFT ($N=256$) | `RANDOM_CANCEL_PHASE_NULL` | **`-2.99`** | `1.411` | `6.91e-4` | `0.999998` | **CAUGHT** (Q2 BLER `1.00`) |
| CM ($h=3$) | `DEG2_M3_EXACT_LOSSLESS` ($M=3$) | `300.00` | `7.20e-16` | `5.81e-14` | `1.000000` | PASS (`bitAcc = 1.00`) |
| CM ($h=3$) | `DEG2_M2_INSUFFICIENT_ROOTS_FAIL` ($M=2$) | **`-5.63`** | `1.912` | `9.90e-15` | `1.000000` | **CAUGHT** ($u^2,v^2,uv$ leak) |
| CM ($h=3$) | `DEG2_M3_DROP_UNCOMPUTE_INVERSE` | **`-0.12`** | `1.014` | `1.03e-3`* | `1.00003` | **CAUGHT** (`bitAcc = 0.34`, `-73 dB`) |
| CM ($h=3$) | `DEG2_M3_RANDOM_PHASE_NULL` | **`-42.91`** | `139.8` | `15.03` | `0.25304` | **CAUGHT** (blowup + corruption) |
| CM ($h=3$) | `DEG2_M3_DIRTY_CARRIER_TAMPER` | `69.69` | `3.28e-4` | **`0.6065`** | `0.91633` | **CAUGHT** (restoration gate) |
| CM ($h=3$) | `DEG3_M4_CUBIC_EXACT_LOSSLESS` ($M=4$) | `291.84` | `2.56e-15` | `2.73e-14` | `1.000000` | PASS (`bitAcc = 1.00`) |
| CM ($h=3$) | `DEG3_M3_INSUFFICIENT_ROOTS_FAIL` ($M=3$) | **`-42.34`** | `130.9` | `5.85e-14` | `1.000000` | **CAUGHT** ($u^3,v^3$ leak, `bitAcc=0.50`) |
| Part B ($N=256$) | `NOMINAL_TWIN_ARM_PCM` ($\sigma=10^{-4}$) | `70.94` | `2.84e-4` | `4.02e-4` | `0.9999997` | PASS (`dirtySupp = 73.92 dB`) |
| Part B ($N=256$) | `ARM_B_BLOCKED_NO_CANCELLATION` | **`0.00`** | `1.000` | `3.96e-4` | `1.0000006` | **CAUGHT** (`dirtySupp = 0.00 dB`) |
| Part B ($N=256$) | `ORDINARY_MIRROR_NO_PCM_FAB005` | `17.04` | `1.41e-1` | **`1.400`** | **`0.01947`** | **CAUGHT** (restoration destroyed) |
| Part B ($N=256$) | `PCM_SELF_HEALING_FAB005` (with PCM) | `17.06` | `1.40e-1` | **`4.03e-4`** | **`0.9999997`** | PASS (static fab self-healed!) |
| Part B ($N=256$) | `DETUNED_SCATTERING_MESH_CAUSALITY` | **`-3.03`** | `1.417` | `4.01e-4` | `1.0000024` | **CAUGHT** (proves arithmetic locus!) |

*Note on `DEG2_M3_DROP_UNCOMPUTE_INVERSE`: Dropping child uncomputation leaves linear $L$ accumulation on the dirty register across the $M=3$ loop, which happens to cancel on the register via $1 + \omega_3 + \omega_3^2 = 0$ while completely destroying the nonlinear tree output (`SNR = -0.12 dB`, `bitAcc = 0.34`, `-73 dB` drop vs nominal `72.7 dB`), cleanly enforcing the M257 inverse-necessity control.*

---

## 5. Part B: Instance-Coupled Physical Wave Architecture for M272 (Solving `ARITHMETIC_LOCUS.md`)

### 5.1 Architecture Diagram & Operational Physics

In E151, E159, and E166-E174 (`ARITHMETIC_LOCUS.md`), the host CPU computed the arithmetic transform and merely transmitted a phase label on the carrier. In our Part B **Instance-Coupled Twin-Arm $\pi$-Antipodal Catalytic Butterfly Interferometer with Physical Phase-Conjugate Mirror (PCM)**, the host CPU performs zero DFT or matrix arithmetic:

```text
  Dirty wave field tau_0(t) in (S^1)^N      Raw input x_j ONLY (local push-pull V_j, ZERO host DFT)
                  |                                             |
                  v                                             v
          [50/50 Splitter] ------> Arm A: (tau_0 + x)/sqrt(2) --+--> [Passive Coupled-Resonator   ]
                  |                                                  [Butterfly Scattering Mesh   ]
                  +--------------> Arm B: (tau_0 - x)/sqrt(2) -----> [M_fwd = U_F (depth L=log2 N)]
                                                                                |
                                                                                v
                                                                 [pi-Antipodal 50/50 Hybrid]
                                                                    /                    \
                                             Dark Port (Detector)  /                      \  Bright Port
                                       psi_D = (psi_A - psi_B)/sqrt(2)               psi_S = (psi_A + psi_B)/sqrt(2)
                                             = U_F(x)  [U_F(tau_0) CANCELS!]               = U_F(tau_0)
                                                                                              |
                                                                                              v
                                                                                [Physical DFWM / Parametric]
                                                                                [Phase-Conjugate Mirror PCM]
                                                                                [    psi_S -> psi_S^*      ]
                                                                                              |
                                                                     Backward through EXACT SAME reciprocal mesh
                                                                     M_bwd = M_fwd^T  =>  M_fwd^T (M_fwd tau_0)^*
                                                                                      = (M_fwd^dagger M_fwd)^* tau_0^*
                                                                                      = tau_0^*  (100% static-fab self-healing!)
```

### 5.2 Continuous-Time RK4 Coupled-Mode Theory (CMT) Silicon Phononic Verification ($N = 8, L = 3$)

Each $2 \times 2$ physical coupler integrates $\dot{a}_u = -(\kappa/2) a_u - i g a_v$, $\dot{a}_v = -(\kappa/2) a_v - i g a_u$ ($\kappa = \omega_0 / Q$, $g / \omega_0 = 0.01$, $T_{\text{gate}} = \pi / (4g) = 12.5$ cycles/stage, $\gamma_{\text{CMT}} = \pi \omega_0 / (8 g Q)$) with RK4 (`200` steps/stage), paired with a Yariv-Pepper counter-propagating DFWM Phase-Conjugate Mirror ($\frac{dA_f}{du} = -i A_b^*$, $\frac{dA_b}{du} = +i A_f^*$ at $\kappa_p L_{\text{pcm}} = \pi/4$, boundary shooting residual **`1.430e-13`**):

| Carrier Class | Silicon Rung | $f_0$ | $Q$ | $\gamma_{\text{CMT}}$ / stage | $\tau_{\text{RT}}$ ($L=3$) | $\sigma_\phi$ (rad) | Dark Phase RMS (rad) | Rest Fid ($\cos$) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Ideal Lossless CMT | `S0` | `1 MHz` | $\infty$ | `0` | `75.0 us` | `0` | **`3.458e-12`** | **`1.00000000`** |
| P0 Quartz FC-135 | `S1-S3` | `32.768 kHz` | `25,000` | `1.57e-3` | `2.29 ms` | `1e-3` | `2.242e-3` | `0.99999746` |
| Silicon MEMS | `S4-S7` | `10 MHz` | `100,000` | `3.93e-4` | `7.50 us` | `1e-4` | `2.544e-4` | `0.99999998` |
| Si Phononic Crystal | `S7-S9` | `1 GHz` | `1,000,000` | `3.93e-5` | `75.0 ns` | `1e-5` | `2.403e-5` | `1.00000000` |
| Si Optomechanical | `S8-S9` | `5 GHz` | `10,000,000` | `3.93e-6` | `15.0 ns` | `1e-6` | `2.026e-6` | `1.00000000` |

### 5.3 Phase-QEMU V13 / M272 Blind Statistical Adjudication & Power Analysis

Aligned directly with `PHASE_QEMU_V13_PRE_ENROLLMENT_CAMPAIGN_CONTRACT.md` (RFC 8949 deterministic CBOR + untagged RFC 9052 Ed25519 COSE_Sign1 + RFC 9334 RATS role separation; wrapped phase TOST margin $\Delta_{\text{TOST}} = 80{,}000\,\mu\text{rad} = 0.08\text{ rad}$; exact one-sided Clopper-Pearson lower bound $p_{\text{LB}} \ge 0.65$ for $|\Delta\phi| \le 40{,}000\,\mu\text{rad} = 0.04\text{ rad}$; familywise $\alpha_{\text{fam}} = 0.05$).

The M272 Dual-Rail Catalytic campaign extends V13's 2-endpoint (4-decision, $\alpha_{\text{per}} = 0.0125$) plan to a **3-endpoint (6-decision, $\alpha_{\text{per}} = 0.008333$) Bonferroni family**:
- `EP1_DARK_PORT_OUTPUT`: Dark-port instance-coupled wrapped phase error vs ideal $U_F(x)$
- `EP2_PCM_CARRIER_RESTORATION`: PCM Lorentz-reciprocal dirty-carrier restoration wrapped phase error vs $\tau_0$
- `EP3_MULTIGEN_G10_STABILITY`: Generation-10 cumulative dirty-carrier phase stability on the same carrier with zero resets
- **3 Mandatory Failing Controls** (never promoted into primary family): `ARM_B_BLOCKED`, `ORDINARY_MIRROR_NO_PCM`, `DETUNED_SCATTERING_MESH_CAUSALITY`.

**Exact Clopper-Pearson Feasibility (`alpha_fam = 0.05`, `p_LB >= 0.65`):**
- `n = 12`: `k_min = 12/12` (both V13 4-dec and M272 6-dec; zero outlier margin)
- `n = 18`: `k_min = 17/18` (1 outlier margin)
- `n = 24`: `k_min = 22/24` (2 outlier margin, **recommended M272 enrollment size**)
- `n = 36`: `k_min = 31/36` (5 outlier margin)
- `n = 48`: `k_min = 39/48` (V13) / `40/48` (M272)

**Blind Campaign Power (`N = 256` Twin-Arm + PCM, `1,500` Monte Carlo Campaigns per Tier):**

| Carrier Tier | $\sigma_\phi$ (rad) | EP1 Std (rad) | EP2 Std (rad) | EP3 Gen-10 Std (rad) | Power $n=12$ (V13 / M272) | Power $n=24$ (V13 / M272) | M272 Eligibility |
|---|---:|---:|---:|---:|---:|---:|---|
| HDA 60 Hz Mains (`hw:2,0`) | `0.103` | `0.2191` | `0.3422` | `0.7712` | `0.0% / 0.0%` | `0.0% / 0.0%` | **INELIGIBLE** |
| E170 FM Sideband Audio | `0.035` | `0.0718` | `0.1086` | `0.3173` | `0.0% / 0.0%` | `0.0% / 0.0%` | **INELIGIBLE** |
| Loose Bench PZT | `0.010` | `0.0206` | `0.0310` | `0.0884` | `3.3% / 0.0%` | `8.9% / 0.0%` | **INELIGIBLE** |
| P0 Quartz FC-135 Tier | `1e-3` | `0.0020` | `0.0031` | `0.0091` | `100.0% / 100.0%` | `100.0% / 100.0%` | **ELIGIBLE (S1-S3 bridge)** |
| Silicon MEMS Tier | `1e-4` | `0.0002` | `0.0003` | `0.0010` | `100.0% / 100.0%` | `100.0% / 100.0%` | **TARGET (S4-S7, INT-grid)** |
| Si Phononic / Optomech | `1e-5` | `0.00002` | `0.00003` | `0.00010` | `100.0% / 100.0%` | `100.0% / 100.0%` | **TARGET (S8-S9, CM h=6)** |

**Adversarial Control Rejection (`n = 24`, `1,500` Campaigns Each):**
- `ARM_B_BLOCKED_NO_CANCELLATION` (`phRMS = 0.8862 rad`): **`100.00%` rejected** (`0.00%` false-pass)
- `ORDINARY_MIRROR_NO_PCM_FAB005` (`phRMS = 1.7948 rad`): **`100.00%` rejected** (`0.00%` false-pass)
- `DETUNED_SCATTERING_MESH_CAUSALITY` (`phRMS = 1.8145 rad`): **`100.00%` rejected** (`0.00%` false-pass)

### 5.4 Quantitative M272 Hardware Enrollment Spec Behind Phase-QEMU V13 / V14

| Hardware Parameter | Minimum Gate (P0 / V13 $N \le 256$) | Silicon Target ($N = 4096$ INT / $G \ge 50$) | Cook-Mertz $h = 6$ Restoration Target |
|---|---|---|---|
| Differential arm phase noise $\sigma_{\phi,\text{diff}}$ | `<= 1.0e-3 rad` | `<= 3.6e-4 rad` (`1.0e-4 rad` nominal) | `<= 1.0e-5 rad` |
| Round-trip dynamic phase jitter $\sigma_{\phi,\text{dyn}}$ | `<= 1.0e-3 rad` | `<= 1.0e-4 rad` | `<= 1.0e-5 rad` |
| Static fab phase error $\sigma_{\phi,\text{fab}}$ (PCM return) | Self-healed (tested to `0.25 rad`) | Self-healed (`< 1e-14` matrix residual) | Self-healed |
| Static fab trim (forward dark port $U_F(x)$) | `<= 1.0e-3 rad` | `<= 1.0e-4 rad` | `<= 1.0e-4 rad` |
| Twin-arm CMRR (against 60 Hz / thermal drift) | `>= 40 dB` | `>= 60 dB` | `>= 60 dB` |
| Passive resonator quality factor $Q$ ($n_{\text{cyc}}=12.5$) | `>= 2.5e4` (FC-135 quartz) | `>= 1.0e5` (Si MEMS) | `>= 1.0e6..1.0e7` (or active limit cycle) |
| PCM reflectivity match $|\delta R_{\text{PCM}}|$ | `<= 1.0e-2` | `<= 1.0e-3` | `<= 1.0e-4` |
| Blind campaign sample size $n$ per endpoint | `n = 24` (`k_min = 22/24`) | `n = 24` (`k_min = 22/24`) | `n = 24` (`k_min = 22/24`) |

---

## 6. Independent Verification Ledger & Artifacts

All 8 independent cross-verification checks between `n6_wave_catalysis.c` (`gcc -O3 -Wall -Wextra -Werror`, `101.11 s`) and `n6_verify_and_analyze.py` (zero shared code, `25.33 s`) passed:
1. `dft_lossless_matrix_and_sha256_pass`: `True` ($N=16, 64, 256$: max errors `6.42e-15..1.23e-13`, exact `hashlib.sha256` match)
2. `dft_exact_analytical_theory_parity_pass`: `True` (max relative diff vs closed-form unitary theorems across entire sweep: `5.05%` output, `3.97%` restoration)
3. `dft_passive_loss_exact_parity_pass`: `True` (`0.02%..0.33%` vs $\sqrt{(1-e^{-\gamma L})^2 + (e^{-\gamma L}-e^{-3\gamma L})^2}$)
4. `cook_mertz_independent_python_pass`: `True` (`7/7` exact checks including $M=2$ deg-2 fail and $M=3$ deg-3 fail)
5. `pcm_lorentz_reciprocity_matrix_theorem_pass`: `True` ($\|S_{\text{fwd}}^T S_{\text{fwd}}^* - I\|_F \le 1.19 \times 10^{-14}$ up to $\sigma_{\text{fab}} = 0.25\text{ rad}$)
6. `cmt_rk4_dfwm_pcm_pass`: `True` (Yariv-Pepper DFWM shooting residual `1.430e-13`)
7. `cmt_rk4_lossless_butterfly_pass`: `True` (RK4 continuous-time $N=8$ butterfly + PCM dark phase RMS `3.458e-12 rad`)
8. `all_adversarial_controls_100pct_rejected`: `True` (`100.00%` rejection across `1,500` blind campaigns per control)

**Files produced in `n6_physical_wave_catalysis/`:**
- `n6_wave_catalysis.c` (compiled C `-O3` simulation engine)
- `n6_verify_and_analyze.py` (independent Python/NumPy/SciPy verifier, RK4 CMT ODE solver, V13/M272 power analyzer)
- `sim_raw_n6.json` (raw C simulation output)
- `evidence_n6.json` (unified, independently verified RFC 8259 evidence artifact)
- `FINDINGS_N6.md` (this report)
