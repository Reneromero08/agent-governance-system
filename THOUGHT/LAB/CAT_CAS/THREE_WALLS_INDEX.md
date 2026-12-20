# THREE_WALLS_INDEX.md -- Canonical Wall Map (`C-Wall 0..4`)

**Updated:** 2026-12-20
**Scope:** Navigation front door (mirrors Obsidian `Core/The Wall/THE_WALL.md`). Historical lineage lives in `THOUGHT/LAB/CAT_CAS/CHANGELOG.md`.

---

## 1. Essence

A **Wall** is a boundary projection `W : X -> X / ~` that keeps an invariant `I` readable while hiding an orthogonal relation `Q` (`pi(x1) = pi(x2)` while `Q(x1) != Q(x2)`). Four modes: **Representation** (`D = 0`, absent), **Access** (`D > 0`, unreached), **Computational** (complexity barrier), and **Operational** (gate).

---

### Which observation breaks a symmetry?

[Riemann, the critical line, L-functions, the torus and conformal maps](active/riemann_holtz_2612/PHASE_BALANCE.md)
gives an exact pair with equal zero heights and identical finite positivity matrices.
One different log length separates them. [Wall 3](active/c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md)
tests the related question of when locally compatible shifts fail a global parity check.
Both are representation tests. The complexity questions below remain open.

[Phase experiment history](active/riemann_holtz_2612/PHASE_HISTORY.md) records which claims survived, why others were set aside and how to recover the conversation.

[Observer geometry](active/riemann_holtz_2612/OBSERVER_GEOMETRY.md) separates representation, measurement and decision losses. [Move the probe](active/riemann_holtz_2612/observer.html) to see when four readings replace eight and what calibration costs.

## 2. The 5 Active Open Complexity Walls (`C-Wall 0..4`)

| ID | Open Wall | Exact Barrier to Break | Structural Role |
|---|---|---|---|
| **`C-Wall 0`** | **Dihedral HSP / Lattice** | Recover the missing `sin` sign across the dihedral fold (`d <-> N - d`), beating Kuperberg `2^{O(sqrt n)}` / Regev 1-bit-LWE. | Complexity cost of escaping the even `cos` fold. |
| **`C-Wall 1`** | **Wigderson 1992 (`[BBRS98]`)** | Directed `STCONN` in `O(n^{1 - eps})` space AND `poly(n)` time (past `n / 2^{Theta(sqrt(log n))}`). | `NL` space-time barrier. |
| **`C-Wall 2`** | **Multitape `T^{1/2 - eps}` Space** | General `DTIME(T) <= DSPACE(T^{1/2 - eps})`: break `S_cat * S_clean = T` past Williams `O(sqrt(T log T))`. | Shares the depth-compression core (`H * log b -> o(H)`) with `C-Wall 3`. |
| **`C-Wall 3`** | **Adaptive Catalysis (`NC^2 <= CL` & `TreeEval in L`)** | Break fixed oblivious circuits and linear LDCs via nonlinear shears, batched/non-abelian codes, or adaptive uncomputed queries. | **Master-Key Bridge:** primary lever for `C-Wall 3`, `C-Wall 2`, and `C-Wall 1`. |
| **`C-Wall 4`** | **Weak ETH** | `2^{O(n^{1 - eps})}` SAT (breaking past Family 378's `1 / sqrt(log n)` ceiling). | Orthogonal algebraic/combinatorial SAT frontier. |

---

## 3. Moonshot Protocol

1. Pick one target (`C-Wall 0..4`) and state the exact bottleneck being attacked.
2. Read `moonshot_core/TREE_LEDGER.md` first; never re-walk a pruned method.
3. Attack the **unrestricted core** only (zero `param < 1/2` special-case carving).
4. Run a 10-line math kill-check before writing code.
5. Test survivors with a `< 150`-line candidate in `< 2s` against `moonshot_core/core_wall2_harness.py`.
6. Log dead branches in 2 lines (`PRUNED`) and jump branches; formalize in Lean **strictly after a crossing** (`tools/moonshot_lint.py`).

---

## 4. Minimum Context Boot

1. `THOUGHT/LAB/CAT_CAS/LAB_MAP.md` -- 1-page master lab boot map (active, dormant gold, primitives, baselines, refuted).
2. This file (`THOUGHT/LAB/CAT_CAS/THREE_WALLS_INDEX.md`) -- 1 page, the 5 open walls.
3. `THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md` -- pruned methods and open strikes; section `1A` carries the mapped 2026 literature baseline and trap quarantine (`arXiv:2602.14320`, `2610.24377`, `2610.15554`, `2602.21088`).
4. `THOUGHT/LAB/CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py` -- immutable unrestricted benchmark oracle.
5. `THOUGHT/LAB/CAT_CAS/AGENTS.md` (Section `0.4`) and `THOUGHT/LAB/CAT_CAS/DIRECTION_LOCK.md`.
6. `THOUGHT/LAB/CAT_CAS/CHANGELOG.md` -- full historical archive and completed baseline log.
