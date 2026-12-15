# Catalytic QEMU modular kernel 15.1 · independent audit

> This audit records the original build. See [revision 2 fixes and replay instructions](HARDENING.md) for the current kernel.

**Hold general-purpose solver and pipeline sign-off.** The published workloads reproduce. On other inputs the same ELF can report a false contradiction, return a wrong value after claiming fallback, and continue a pipeline after a leaf refuses. Correct those first. The two published OP 56 verdicts survived an independent check.

Audited on 2026-12-15 against the files introduced in `9e0092a3e`. The build uses 20 C translation units plus Multiboot assembly, including V10 through the legacy adapter. The [audit replay](replay.py) and [observations](receipt.json) are separate from the kernel, the original runner and its results. The review covers dispatch, composition, the 15.1 workload suite, OP 52–59 and selected legacy integrations. It does not certify every input or every older leaf.

## What reproduced

- Rebuilt the 547,512-byte ELF with the original flags. SHA-256 was `ca0ec5348b7cdda8b0e20374a8734d1423cccedcb948c03198761907a4433d1f`. OP 42 reported 57 leaves. OP 18 and OP 44 provide the other two operations. The four-unit compatibility ELF also booted and reported 41 leaves.
- All 17 normal boots passed. All 72 default negative cases were rejected. Every saved field matched [the original record](../unite_4pillars_grand_v15_1_results.json) after excluding timing, the derived timing ratio and the build path. That record contains a sample of 12 rejections. The replay also checked all 89 outer serial records.
- For the 255-variable instance, truth tables from the raw clauses gave 170 GF(2) equations of rank 169. XORing all 170 gives `0 = 1`. For the 200-variable instance, 188 independent equations leave 12 free variables. Of 4,096 assignments, exactly one satisfies all 1,008 clauses. Its low word matches the guest. The full independently derived witness is in `checks.op56_sat`. The guest emits only the low word. [Independent checker](replay.py#L120) · [guest output](../v11_modular_core/plugin_wall4_gf2_probsat.c#L524)

## Findings in repair order

### 1. Critical · OP 56 can declare a satisfiable formula UNSAT

The [parser](../v11_modular_core/plugin_wall4_gf2_probsat.c#L446) accepts repeated variables. The [parity extractor](../v11_modular_core/plugin_wall4_gf2_probsat.c#L125) sets each coefficient bit with OR. Repeating a variable twice must cancel its coefficient over GF(2).

The [12-clause regression](replay.py#L177) uses triples `(x,x,y)`, `(y,y,z)`, `(x,x,z)` and the four negation masks `0,3,5,6` on each. The intended equations reduce to `y=1, z=1, z=1`. Enumeration gives `011` and `111`. Z3 returned SAT and the guest's pure path found zero unsatisfied clauses. The hybrid path instead built a triangle of pairwise inequalities and reported `parity_unsat=true` at row 2. Its `full_cnf_unsat=12` is a [sentinel](../v11_modular_core/plugin_wall4_gf2_probsat.c#L481). No assignment was scored in that branch.

**Repair.** Keep repeated-variable groups in the residual CNF or explicitly require distinct indices at admission. If supporting duplicate literals in parity rows, toggle each coefficient and check the resulting equation. Require a checkable contradiction or full witness before publishing a verdict. Include the eight-assignment truth table in regression tests.

### 2. High · A refused leaf can count as a successful stage

The [leaf ABI](../v11_modular_core/holo_v11_abi.h#L84) returns `void`. [OP 18](../v11_modular_core/v11_core_registry.c#L248) and [OP 44](../v11_modular_core/plugin_catalytic_ir_router.c#L205) check restoration and bus differences. Neither receives the leaf's semantic result. The [host checker](../unite_4pillars_grand_v15_1.py#L144) accepts the outer hashes without requiring a successful sequence.

I followed the stock OP 59 refusal case 70 with OP 42. Both containers emitted the refusal and ran OP 42. OP 18 returned `stages_ok=2` and OP 44 returned `nodes_restored=2`. Both calls to `run_kvm_checked` succeeded. Restoration and completion need separate status fields.

**Repair.** Propagate an explicit per-leaf result, stop on refusal unless the program declares a recovery edge, and withhold failed bus output. Check nested errors, preflight, expected completion, cap stops, dirty stops and mask violations on the host. Centralize capsule admission as well. Direct [leaf dispatch](../v11_modular_core/v11_core_registry.c#L475) still delegates OP 39/40 to the [older V10 verifier](../holo_qemu_unified_4pillar_vm_v10.c#L12561), while composition uses [V15.1 checks](../v11_modular_core/v11_legacy_ops.c#L51). This last observation is from source review.

### 3. High · Five valid legacy workloads stop under the new bus checks

[Existing V7 and V8 payloads](replay.py#L241) ran under OP 44 with OP 42 as the final marker. OP 55 supplied a live bus for the three consumers. All five leaves reported clean work areas. All five routes raised `bus_mask_violation`, restored the full tape and stopped before OP 42. The [module descriptors](../v11_modular_core/v11_legacy_ops.c#L105) disagree with the writes below.

| Leaf | Declared write mask | Changed slots outside mask | Implementation |
|---|---|---|---|
| 26 | `0x00` | 4 | [MDL guard](../holo_qemu_unified_4pillar_vm_v10.c#L7987) |
| 27 | `0x10` | 6 | [Bitplane](../holo_qemu_unified_4pillar_vm_v10.c#L8091) |
| 28 | `0x0f` | 4 | [Jitter](../holo_qemu_unified_4pillar_vm_v10.c#L8184) |
| 31 | `0x20` | 7 | [Two-tape](../holo_qemu_unified_4pillar_vm_v10.c#L9495) |
| 32 | `0x0f` | 4, 6, 7 | [Cold48](../holo_qemu_unified_4pillar_vm_v10.c#L9859) also writes zero to slot 5 |

**Repair.** Reconcile intended bus ownership with the legacy adapter and keep enforcement enabled. Check actual writes, including writes of unchanged values, if the policy governs access. Add end-to-end compatibility cases that require the last consumer to execute. In OP 18, OP 32 alone stopped the pipeline with zero successful stages, yet its values remained in the returned `final_bus`. The four-unit link and registry boot miss these failures.

### 4. High · OP 57 counts fallback without applying it

The [solver](../v11_modular_core/plugin_factored_neural_patch.c#L323) computes on a local matrix, perturbs a solution coordinate on request, checks row residuals and discards the fallback entry with `(void)g_p57_pr_fb[r]`. It still [emits](../v11_modular_core/plugin_factored_neural_patch.c#L389) the original solve flag and perturbed coordinate. The [stock test](../unite_4pillars_grand_v15_1.py#L1123) perturbs coordinate three but only checks counters on that run.

The [audit](replay.py#L188) validated the supplied fallback vector against all eight equations, then selected coordinate zero. The guest returned `solved=true`, zero verified rows, eight fallbacks and **24,825**. The verified value was **24,824**.

**Repair.** A failed equation in a coupled system need not identify the incorrect coordinate. Substitute and verify the entire fallback vector, or refuse to publish. Bind success and the reported result to the final vector. Exercise each fault position and a singular system.

### 5. Medium · Two exactness checks accept invalid geometry

- **OP 54.** The [winding routine](../v11_modular_core/plugin_topo_goe_sensors.c#L95) checks vertex distance. An edge from `(2048,0)` to `(-2048,0)` crosses the origin. A triangle closed by `(0,2048)` still returned `ok=true, W=0`. Reject origin-touching edges before angle accumulation. The [QWZ path](../v11_modular_core/plugin_topo_goe_sensors.c#L149) also returned Chern numbers `[0,1,0]` at masses `[-2,0,2]`. Its own vector vanishes at a high-symmetry momentum for each mass, so normalization is undefined. Return a gap/validity result before rounding flux.
- **OP 59.** The [midpoint test](../v11_modular_core/plugin_frontier_unify.c#L236) shifts the endpoint sum right by one. With weights `[1,-1]`, the four dot products `[0,0,1,0]` pass despite an exact midpoint of 1/2. Require checked equality to twice the base. Bound the signed products, sums and unsigned radius squares before accepting arbitrary inputs. The saved small radius inequality itself is correct.

## Which computations need the tape?

The [control build](replay.py#L284) first reproduced the original ELF by relinking unchanged objects. It then suppressed the 68 direct work-tape store statements in OP 52–59, including their inverses, through compiler input only. It left the boot initializer, router, bus helpers and separate diagnostic tape intact. It replayed the same 16 workload packets. A change establishes a data dependency in this implementation. It cannot establish space savings or computational advantage.

| Operation | Observation when work-tape writes were skipped |
|---|---|
| 52 | Both J-space prediction masks became all ones. |
| 53 | Total detected peaks on the signal panel fell from 48 to 0. |
| 54 | Winding, holonomy, Chern and Hatano–Nelson changed. Random-matrix statistics stayed identical. |
| 55 + 44 | Both Compass panels were byte-identical. Boundary and oscillator results changed, while the flinch signal and outer trace stayed identical. |
| 56 | The contradiction disappeared. The SAT result went from 0 to 98 violated clauses. Elimination itself runs in [ordinary buffers](../v11_modular_core/plugin_wall4_gf2_probsat.c#L230) after tape readback. |
| 57 | The altered-limb control went from 4 changed steps to 0. The Primon result and prefix check stayed identical. |
| 58 | The four-snapshot score went from −409 to 0. Vote results stayed identical. |
| 59 | B16 and the 92-site case were byte-identical. W₄,₁₁ fell from 32,768 to 30,720 correct. |

The generic `nk_skip_uncompute_detected` flag stayed true in **16/16** controls. It detects a separate [diagnostic bit change](../v11_modular_core/plugin_frontier_unify.c#L110). For a catalytic claim, suppress the forward operation and require a changed answer or refusal. Separately skip the real inverse and require restoration failure. Charge shadow copies and ordinary workspace. In particular, [Compass](../v11_modular_core/plugin_flinch_boundary_guard.c#L168) keeps the incumbent in locals, [B16](../v11_modular_core/plugin_frontier_unify.c#L168) grades before tape use and [Primon](../v11_modular_core/plugin_frontier_unify.c#L232) compares local dot products.

## Evidence limits

- **Restoration.** The independent host check matched the expected 16 KiB SHA-256 and packet digest for 17 normal and 60 negative boots. Ten others stopped before initialization. Two [unknown-opcode exits](../v11_modular_core/v11_core_registry.c#L460) came after initialization and emitted no tape hashes. The [certifier](../unite_4pillars_grand_v15_1.py#L374) treats a missing field as success. Report 77 verified, 10 inapplicable, 2 unverified. No observed hash mismatched.
- **Routing.** With the alert on and off the node paths were `[0,2]` and `[0,1]`. Both executed `[55,42]`. The [two destination instructions](../unite_4pillars_grand_v15_1.py#L651) are byte-identical registry queries. Branch selection and local rollback reproduce. A recovery claim requires distinct continuations and an independently verified recovered result.
- **Models and measurement.** [OP 52](../unite_4pillars_grand_v15_1.py#L702) gives two linear readers the generating direction plus unequal noise (0.08 vs 0.45). [OP 57](../unite_4pillars_grand_v15_1.py#L733) imposes a singular spectrum, builds its own teaching target and supplies four independent inputs. [OP 59](../unite_4pillars_grand_v15_1.py#L883) uses generated zero-sum weights, paired ticks and supplied diameter/radius. These are arithmetic fixtures. They cannot establish learned transfer, recurrent inference or reconstruction of the original 92-site instrument.
- **Identity and integrity.** [OP 58](../v11_modular_core/plugin_taskholo_commonsense.c#L67) compares public SHA-256 digests with packet-supplied enrollment. The invariant is outside the digest. Describe this as a consistency test. Authenticated votes require independent trust and authenticated data covering the decision fields.
- **Statistics.** [OP 54](../v11_modular_core/plugin_topo_goe_sensors.c#L458) uses 16×16 complex GUE and 24×24 GOE/Poisson. [OP 53](../unite_4pillars_grand_v15_1.py#L1184) reports RMS of the larger error in each two-peak case. The stored 24/24 and 0/24 are fixture counts. [Summing concurrent VM durations](../unite_4pillars_grand_v15_1.py#L395) measures overlap. A speedup comparison needs a sequential run under the same conditions.
- **Provenance.** The runner at `9e0092a3e` and the audited working file both hash to `66d3895c70b8cf56…`. The initial handoff lists `3e6bd93fb95d15d6`. The saved results and C fingerprints matched. The [original runner](../unite_4pillars_grand_v15_1.py#L59) defaults to a shared directory outside the Lab, replaces prior serial files and writes the reference JSON. The replay redirects both destinations into a fresh managed payload.

## Replay

From the Lab root with the repository Linux environment, KVM access, GCC and the original CPU set available, use a new managed allocation. QEMU runs without a viewer and inherits reduced CPU and I/O priority. The receipt covers **119 boots** in one run, comprising 89 stock, 8 additional checks including the compatibility boot, 6 legacy compositions and 16 write-suppression controls. The stock success banner appears first. For this revision, the final six `FAIL` lines and exit code 1 reproduce the audit findings. A traceback or a missing receipt means the run did not complete.

```bash
bridge=CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge
payload="$(codex-scratch allocate kb151-replay --kind temp --reason 'V15.1 audit replay')"
TMPDIR="$payload" TEMP="$payload" TMP="$payload" XDG_CACHE_HOME="$payload/cache" \
  PYTHONPYCACHEPREFIX="$payload/cache" COVERAGE_FILE="$payload/.coverage" \
  "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B -W error "$bridge/audit_v15_1/replay.py"
cmp "$bridge/audit_v15_1/receipt.json" "$payload/audit_v15_1/receipt.json"
```

After inspecting the results, record release of your disposable allocation with `codex-scratch release "$payload" --reason 'V15.1 audit replay checked'`. The reference is specific to this source, compiler and generated inputs. The checks stop on a changed baseline. Review changes before refreshing any reference.

```text
FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: V15.1 audit
CORE_TARGET: modular kernel correctness
BRANCH_STATUS: OPEN
carrier: catalytic_tape
geometry: 4096 dirty words, including an eight-word routing bus
tape-native loop: initialize, perturb, read, undo, verify against host SHA-256
repro: python -B -W error audit_v15_1/replay.py
hardware dependency: none
```
