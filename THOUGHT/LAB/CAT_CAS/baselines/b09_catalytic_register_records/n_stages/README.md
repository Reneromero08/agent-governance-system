# Neon Catalytic Phase Frontier (`neon/catalytic-phase-frontier`)

**Lean replay.** The archived projects now target Lean 4.37.1. See the
[rebuild guide and axiom comparison](../../../../_refactor/REPLAY_GUIDE.md#archived-catalytic-register-proofs).
Historical 4.35.0 reports describe the original runs.

**Canonical Wall Map:** `THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md` (`C-Wall 0..4`)
**Active Moonshot Factory (START HERE):**
- `moonshot_core/TREE_LEDGER.md` -- Single source of truth for pruned methods and open moonshot strikes.
- `moonshot_core/core_wall2_harness.py` -- Immutable unrestricted core oracle (`balanced_s5_pingpong`, `tall_skinny_treeeval`, `coupled_2tape_nonoblivious`).
- `moonshot_core/candidate_template.py` -- Compact `< 150`-line candidate starter (copy this, not archived `n15..n44` folders).
- **Mechanical Guard:** `THOUGHT/LAB/CAT_CAS/tools/moonshot_lint.py` (wired into `lab_gate.py`) blocks Axis 16+ special-case carving and premature `lean_proofs/` before a real crossing.

**Archived Baselines:** `n1..n44` and `phase_qemu_v14` (see `THOUGHT/LAB/CAT_CAS/CHANGELOG.md` for full history).

## Historical Campaign Background (Stages N1-N11)
1. **Audio M1-M256 + M257:** In unconstrained clean RAM, stripping the post-hoc inverse from a deterministic software run always yields a faster forward shadow (`M257`).
2. **Audio M267 (V9):** Finite-mode public fixed-axis commuting Gaussian loops reduce to a direct client shadow.
3. **DeepSeek E192 & E225-E235:** Public-table QEMU modes hit `0.50` on `{d, N-d}`, and `E225-E235` retreated into textbook FTQC QROM/CNOT costing.

## The Structural Escape Strategy
In our mechanisms, **the inverse and dirty-tape phase cancellation occur INSIDE the computation itself**:
- Dropping the inverse destroys the output (pure random noise) or breaks bit-exact SHA-256 dirty-tape restoration.
- Refusing the dirty tape under a strict clean-space cap (`S_clean = O(1)` or `O(log n)`) forces every non-catalytic classical algorithm into proven mathematical lower bounds (Bailey/Tompa/Grigoriev for DFT & convolution; Cook-McKenzie pebbling for nonlinear TreeEval).

## Campaign Tracks
- `n1_catalytic_phase_dft/`: Exact Catalytic Phase-DFT & 4-Corner Catalytic Phase-Convolution (`S_clean = O(1)` words, `O(N log N)` time) vs optimal non-catalytic clean-space Bailey 4-step (`Theta(N^(3/2) / sqrt(S))`) and write-once (`Theta(N^2 / S)`).
- `n2_catalytic_holo_treeeval/`: Cook-Mertz roots-of-unity catalytic TreeEval for arbitrary nonlinear functions (SINGLE scalar root output, breaking the `Omega(h * b)` pebbling barrier down to `O(b + h log D)`) + bilinear `pi`/`Q(omega)` holographic matrix TreeEval.
- `n3_nonabelian_commutator_catalysis/`: Non-abelian `S_5` and `SL(2, F_p)` / `SU(2)` commutator catalysis (escaping `M267`'s commuting Gaussian class to compute universal non-affine Boolean/3-SAT/majority formulas on a dirty non-abelian tape).
- `n4_williams_sqrt_space/`: Ryan Williams (STOC 2025) `O(sqrt(t log t))` catalytic space simulation of `t`-time computation + catalytic space compression tests on hard Ising / `#SAT` instances.
- `phase_qemu_v14/`: Compiled QEMU 10.2.4 PCI device (`phase-qemu-v14`, PCI ID `1234:11fe`) hardware-enforcing the clean-register cap, dirty phase tape, SHA-256 atomic restoration gate, QMP migration-sham burn, and live hardware `Gamma(N) -> infinity` scaling sweep.
- `n6_physical_wave_catalysis/`: Continuous-phase `S^1` coupled-oscillator / FM-sideband / silicon-phononic noise-threshold physics analysis connecting catalytic roots-of-unity cancellation to `V13`/`M272`.
- `n7_pnp_toroidal_3sat_hillclimb/`, `n8a_sota_below_ks_sat/`, `n9a_gen5_sat_frontier/`, `n10_t0_sat_calibration/`: SAT frontier & blind SAT-Comp 2024 calibration against `Kissat 4.0.4` (`GEN5` frozen at `21/50` vs `31/50`).
- `n8b_catalytic_register_world_record/`, `n9b_lean_kernel_and_r5_ladder/`, `n10_t1_tame_catalysis/`: Lean 4.35.0 + `leanchecker` verified catalytic register & `Theta(m^4)` matrix-powering world records (down to `eps = 0.6632 < 2/3`, minimal factored `D`, plus affine degree bound `N <= t - 1` and `STame` audit).
- `n8c_poseidon_algebraic_cryptanalysis/`, `n9c_poseidon_non_disjoint_attack/`, `n10_t2_zk_audit_killtest/`: Poseidon1 algebraic sweep (`RF=6, RP=14` CICO-1) and ZK auditor kill-test (`KILL`).
- `n11_door_b_noncommutative/`, `n11_door_b_universal_comm/`, `n11_door_a_treeeval_cal/`: Active Stage N11 Door B (free non-commutative & commutative universal-register linear probes) and Door A (2-block `P(y, z)` `TreeEval` calibration over `F_2`/`F_q`).
