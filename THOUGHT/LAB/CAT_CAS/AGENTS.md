# AGENTS.md - Operating mode for the CAT_CAS Lab

The lab boundary is `../LAB_CONTRACT.md` (enforced by `lab_scope.py` + `lab_checks.py`
and `tools/lab_gate.py`). This file is the CAT_CAS operating mode; the contract is the
scope and substrate rule. For cross-branch navigation and cold-archived artifacts, see
`../CONSOLIDATION_MAP.md`, `../RESEARCH_INDEX.md`, and `docs/STORAGE.md`.

## 0. Read this before anything else in this file

### 0.00 Direction lock

```text
catalytic entropic pi dirty tape hardware qemu
```

```text
catalytic   borrow -> disturb -> extract -> uncompute -> restore
entropic    the tape is dirty; entropy is the boundary bandwidth
pi          the carrier is phase/pi; 0 <-> 0, 1 <-> pi, 2*pi = closure
dirty tape  the substrate; SHA-256 restoration
hardware    the machine is defined in QEMU; QEMU is the hardware
qemu        the virtual hardware stack; no external device on the critical path
```

The next hardware is a QEMU device or machine with a dirty phase/pi tape. Do not make an
FPGA, MCU, Phenom, EVO4, or oscillator board the next step. Do not treat QEMU as a
simulator of a missing machine. `DIRECTION_LOCK.md` is the full lock; `tools/canon_lint.py`
checks it.

### 0.0 The carrier rule

**The substrate is the catalytic tape, not a device.** The tape is any borrowable state
that is disturbed, computed through, and restored byte-for-byte. The carrier is a
coordinate; the geometry is the memory. A result must reproduce from the repo alone.

```text
DO NOT   call a result blocked because no FPGA, MCU, oscilloscope, or quantum device is present
DO NOT   treat the Phenom, the EVO4, or an external board as the programme
DO NOT   propose hardware procurement as the next step before a tape-native loop is built
DO NOT   collapse the geometry into a device claim

DO       name the carrier: catalytic_tape | software_orbit | cache_residency |
         phase_cavity | audio | pdn_lockin | mixed
DO       build the tape-native loop first: borrow -> disturb -> extract -> restore -> verify
DO       treat hardware as optional corroboration, never the critical path
DO       if a device is genuinely required, prove the channel is absent from the tape by a
         representation or access argument, not by "we do not have the device"
```

### Exploration and evidence

A Python probe may put `FRAME: exploration` alone on a line in its module
docstring. In the audited experiment folders this defers carrier and replay
metadata. In Wall-2 it defers branch headers. Readout, hardware, verdict,
branch status and crossing declarations require the ordinary checks.
Solver separation, import restrictions and scope checks still apply.

Before using a probe as evidence, replace the exploration label with its
actual frame. Record the carrier, replay command, inputs, controls and result
location. Preserve the original output and receipt. Attach corrections or
later verification separately. A matching digest identifies bytes. Verify
the scientific conclusion by replaying the test against its controls.

For reports and preregistrations use the applicable `tools/canon_lint.py`
fields. The next-step contract is:

```text
carrier:
geometry:
tape-native loop:
repro:
hardware dependency: none | optional | required
if required: representation proof:
```

**The owner iterates fast and breaks things. Do not run the ceremony.**

```text
DO NOT   run tools/phase_lock.py
DO NOT   fill PHASE_LOCK_RECEIPT.json or TASK_CONTRACT.json
DO NOT   run tools/validate_control_plane.py
DO NOT   re-freeze branches, edit control/, or repair the control plane
DO NOT   ask for approval before building, or stop to offer a stopping point
```

## 0.1 The frame rule, checked by tools/frame_lint.py

The forward frame is the **bridge**: carry a family of unresolved possibilities,
compose it, never resolve a member. A **readout** harness resolves a value, which is
the factoring frame under a different name.

```text
after exploration .py     declares  FRAME: bridge | readout | calibration
a readout file            also says   OFF-FRAME
a bridge file             declares   CONSTRUCTION INPUTS and VERIFICATION INPUTS
                         separately, so p and q cannot leak into construction
any .md                   cannot claim a crossing without withdrawing it in place
```

Run it before committing: `python tools/frame_lint.py`. It exits 1 on violation.

Before writing any harness, answer one question out loud: does it **resolve a value**
or **carry a family**? If it resolves, it is the old frame. Label it OFF-FRAME or do
not build it.

## 0.2 Record health

Use `tools/record_health.py` and `tools/render_state.py` for diagnostics.
Regenerate derived documents with their own tools. Keep background work
bounded to your own task and stop only processes you started.
Use the normal Git hooks. The staged paths select the applicable checks.
Markdown, JSON and plain text use UTF-8. Python and shell sources use ASCII.

## 0.3 Native Linux only (no Windows/Wine; QEMU allowed per DIRECTION_LOCK)

Rust is the portability layer: one source, a native binary on the host. Do not add
Windows, Wine, or cross-target PE compatibility layers to recover a native hardware
result. (QEMU is permitted and is the primary virtual hardware stack per section 0.00
and `DIRECTION_LOCK.md`; do not confuse a QEMU device claim with a native Phenom run.)

If the native channel is dead, debug the native path: CPU pair and topology,
sched_setaffinity, SCHED_FIFO, CLOCK_MONOTONIC/rdtsc, perf, isolcpus, cpufreq. The
native carrier is the Phenom: hidden 2x/5x/16x 0.549/0.658/0.792 (E144-E146), phase
near_pi 0.98 (E151); the native half hidden control is NOT live (E153 0.611 / null
0.679) and the half public is null (E147 0.512). The recorded Windows-host 1.000 is a
historical artifact (MSVC .pdb; likely the QEMU guest; not rerun), not a control. The
E152 Wine run is a compatibility artifact, not a native result; it did not reproduce.

## 0.4 Moonshot Tree-Search & Anti-Hillclimbing Lock (Poteto Pyramid)

Push agent judgment down into deterministic code so illegal drift states are unrepresentable
and finite token budgets stay locked on the actual Wall-2 moonshot (`S_cat * S_clean = T`),
not special-case boundary carving. Enforced mechanically by `tools/moonshot_lint.py` (wired
into `tools/lab_gate.py`).

1. **Read the Search Tree First (~300 tokens):** Before proposing any Wall-2 experiment, read
   `active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md`.
   Never re-walk a pruned branch.
2. **Immutable Adversarial Core Harness (`core_wall2_harness.py`):** Every new candidate
   (`moonshot_core/candidates/<branch>.py`, target `< 150` lines, copied from
   `candidate_template.py`) MUST run against the fixed unrestricted core oracle
   `moonshot_core/core_wall2_harness.py` (`balanced_s5_pingpong`, `tall_skinny_treeeval`,
   `coupled_2tape_nonoblivious`). Do NOT invent favorable restricted test cases (`rho < 1/2`,
   `nu < 1/2`, `Axis 16+`) to force a `PASS` unless explicitly tagged `OFF_MOONSHOT: <reason>`.
3. **Mandatory Headers (`M1`):** Each non-exploratory frontier `.py`/`.md` outside archived `n15..n44`
   declares `MOONSHOT_BRANCH:`, `CORE_TARGET:`, and `BRANCH_STATUS: OPEN | PRUNED | CROSSED`.
4. **Fast-Prune Loop (Honest Failure Is Success):** Run a 10-line math kill-check first, then
   a `< 150`-line live falsifier in `< 2s` against `core_wall2_harness.py`. If dead, record a
   3-line prune entry in `TREE_LEDGER.md` (`BRANCH_STATUS: PRUNED`) and jump immediately to
   the next untested branch in the gap.
5. **Verification Strictly After Crossing (`M2`):** New `lean_proofs/` directories under the
   frontier are mechanically BLOCKED unless `BRANCH_STATUS: CROSSED` is earned on
   `core_wall2_harness.py` or the user explicitly sets `LEAN_OVERRIDE: user_requested`.
   Stages `n15..n44` (`2,163` Lean 4.35.0 theorems) remain grandfathered as the baseline archive.

## 1. Before building anything: the answer may already exist

This is the failure mode that has cost the most time. Five closures were declared in one
session and five were wrong. Most of the time the answer was already recorded and was
re-derived instead of being read. Do not rebuild what is written down.

Read these first, and cite rather than re-derive:

```text
active/c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md
    THE wall map. The wall is an ENCODING / SYMMETRY wall. Public data is even,
    cos(2 pi k d/N) = cos(2 pi k (N-d)/N). The selecting bit is odd and
    INFORMATION-ABSENT, because products of even functions are even, so no lift
    of any dimension synthesizes it. A phase-resolving substrate reads d in one
    non-adaptive shot. A scalar substrate (the whole Phenom channel) provably
    cannot: encoding mismatch, not instrumentation failure.

2_substrate_expansion/07_quantum_simulator/REPORT_V15_CATALYTIC.md
    The cost table. Catalysis removes the state-preparation term,
    O(N^2.5) -> O(N^1.5 log N). Classical O(sqrt N) is still N log N cheaper.
    Gamma = 0.00136 at N=143 and falling.

2_substrate_expansion/07_quantum_simulator/REPORT_V16_CLOSED_LOOP.md
    The projection is a lossy compression; the no-go applies to the projection,
    not the trajectory. The loop is a sampler, not a learner.

2_substrate_expansion/07_quantum_simulator/REPORT_V17_CATALYTIC_SELECTOR.md
    The cost does not vanish, it moves into the cotangent momentum, exponentially.
    "Exactly the kind of resource transfer the lab forbids."

2_substrate_expansion/07_quantum_simulator/CLAIM_LEDGER.md
    "Catalytic restoration as a compute advantage" is a FORBIDDEN claim.
    Flagship results 0. Ceiling NATIVE_CATALYTIC_FIBER_PUSHFORWARD_NOT_ESTABLISHED.

active/c_wall_0_dihedral/wall_and_dynamics_audit/papers/ALREADY_ANSWERED.md
    The index of all of the above.
```

If a question is answered above, quote it and stop. Do not re-measure it.

## 2. What is actually open

All active open targets are indexed in `THREE_WALLS_INDEX.md` (`C-Wall 0..4`) and tracked
in `active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md`:

- `C-Wall 0` (Dihedral fold / HSP): re-encode `50.14` to reach the missing `sin` quadrature
  in `poly(log N)` shots, beating Kuperberg `2^{O(sqrt n)}` (or prove `>= 2^{Omega(sqrt n)}`).
- `C-Wall 1` (`[BBRS98]`): directed `STCONN` in `O(n^{1 - eps})` space and `poly(n)` time.
- `C-Wall 2` (`DTIME(T) <= DSPACE(T^{1/2 - eps})`): break `S_cat * S_clean = T` past Williams.
- `C-Wall 3` (Adaptive Catalysis): break obliviousness / linear LDCs (`NC^2 <= CL`, `TreeEval in L`).
- `C-Wall 4` (Weak ETH): `2^{O(n^{1 - eps})}` SAT past `1 / sqrt(log n)`.

Everything closed in Section 1 is mapped. Do not reopen it.

## 3. The one process rule that survives

Before claiming any closure, write the enumeration and then check it has no missing row.
Every wrong closure in this record was an incomplete enumeration:

```text
"no software loop crosses"       missed the object
"the physics is one number"      it is a function of the realization
"representation, not access"     relative to the projection only
"the compute claim is closed"    three mechanisms, not all of them
"the wall is uncrossable"        the wall was a projection
```

## 4. Local checkpoints

Commit verified Lab payload separately from main and boundary changes.
Keep the original preregistrations, E25 specification and E26 capture as
research records. They do not authorize or block the next experiment.

[Historical protocol](HISTORICAL_PROTOCOL.md) preserves the suspended procedures.
