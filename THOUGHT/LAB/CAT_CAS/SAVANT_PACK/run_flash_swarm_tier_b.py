#!/usr/bin/env python3
"""run_flash_swarm_tier_b.py - Parallel DeepSeek v4.1 Flash swarm for Tier B (_lib codegen).

Launches 4 strictly disjoint `opencode-go/deepseek-v4.1-flash` workers to generate
real, buildable shared libraries under `THOUGHT/LAB/CAT_CAS/_lib/`:
  - Worker 1 (L1-03): `_lib/c/timing/{rdtsc.h,run_config.h,custody.h,lockin.h,workers.h,test_timing.c,Makefile}`
  - Worker 2 (L1-07): `_lib/audio/{dual_lane.c,Makefile}`
  - Worker 3 (L1-06): `_lib/qemu/{phase_tape_common.h,modes.json,test_phase_tape.c,Makefile}`
  - Worker 4 (L1-02): `_lib/lean/{lean-toolchain,lakefile.toml,CatCasLib.lean,audit_generator.py}`

Each worker receives a compact pre-bundled source/blueprint markdown via `-f`,
returns strict ASCII JSON `{"files": {"<rel_path>": "<content>"}, "summary": "..."}`,
and this harness validates and atomically writes all emitted files.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
GEN = SCRIPT_DIR / "_generated" / "swarm_tier_b"

MODEL = "opencode-go/deepseek-v4.1-flash"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def to_ascii(text: str) -> str:
    repls = {
        "\u2014": "--", "\u2013": "-", "\u2192": "->", "\u2190": "<-",
        "\u2194": "<->", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=",
        "\u2248": "~=", "\u00d7": "x", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b7": "*",
        "\u2208": "in", "\u03c0": "pi", "\u03b5": "eps", "\u03a9": "Omega",
        "\u0398": "Theta",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def read_slice(path: Path, max_lines: int = 300) -> str:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    head = "\n".join(lines[:max_lines])
    if len(lines) > max_lines:
        head += f"\n/* ... truncated ({len(lines) - max_lines} more lines) ... */\n"
    return head


def build_bundles() -> Dict[str, Path]:
    GEN.mkdir(parents=True, exist_ok=True)

    # Worker 1: L1-03 C Timing + Custody + Lock-in
    b1 = GEN / "bundle_l1_03_c_timing.md"
    parts1 = [
        "# L1-03 C TIMING UNIFICATION BUNDLE\n",
        "## _lib/c_timing_unification_plan.json\n```json\n"
        + (CC / "_lib/c_timing_unification_plan.json").read_text(encoding="utf-8")
        + "\n```\n",
        "## phase5_8_common.h\n```c\n"
        + read_slice(CC / "dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/src/phase5_8_common.h", 250)
        + "\n```\n",
        "## phase5_8_workers.h\n```c\n"
        + read_slice(CC / "dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/src/phase5_8_workers.h", 120)
        + "\n```\n",
        "## phase5_8_workers.c\n```c\n"
        + read_slice(CC / "dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/src/phase5_8_workers.c", 220)
        + "\n```\n",
    ]
    atomic_write(b1, "\n".join(parts1))

    # Worker 2: L1-07 Audio / Chiral Dual-Lane Unified C Harness
    b2 = GEN / "bundle_l1_07_audio_dual_lane.md"
    parts2 = [
        "# L1-07 DUAL-LANE HARNESS UNIFICATION BUNDLE\n",
        "## _lib/audio_dual_lane_unification_plan.json\n```json\n"
        + (CC / "_lib/audio_dual_lane_unification_plan.json").read_text(encoding="utf-8")
        + "\n```\n",
        "## chiral_dual_lane_fullcontrol.c\n```c\n"
        + read_slice(CC / "active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/hw/chiral/chiral_dual_lane_fullcontrol.c", 200)
        + "\n```\n",
    ]
    atomic_write(b2, "\n".join(parts2))

    # Worker 3: L1-06 QEMU Common Register & Restore Contract
    b3 = GEN / "bundle_l1_06_qemu_common.md"
    parts3 = [
        "# L1-06 PHASE-QEMU COMMON CONTRACT BUNDLE\n",
        "## PHASE_QEMU_REGISTRY.json\n```json\n"
        + (CC / "primitives/p03_qemu_phase_devices/PHASE_QEMU_REGISTRY.json").read_text(encoding="utf-8")
        + "\n```\n",
        "## phase-qemu-v13.c (header & register map)\n```c\n"
        + read_slice(CC / "primitives/p03_qemu_phase_devices/phase_qemu_v13_hardware_adapter_gate/qemu/phase-qemu-v13.c", 240)
        + "\n```\n",
        "## phase-qemu-v11.c (header & register map)\n```c\n"
        + read_slice(CC / "primitives/p03_qemu_phase_devices/phase_qemu_v11/qemu/hw/misc/phase-qemu-v11.c", 120)
        + "\n```\n",
    ]
    atomic_write(b3, "\n".join(parts3))

    # Worker 4: L1-02 Lean 4 Zero-Mathlib Package + AxiomAudit Generator
    b4 = GEN / "bundle_l1_02_lean_pkg.md"
    parts4 = [
        "# L1-02 LEAN 4 PACKAGE BUNDLE\n",
        "## control/LEAN_COMMON_AUDIT.json\n```json\n"
        + (CC / "control/LEAN_COMMON_AUDIT.json").read_text(encoding="utf-8")
        + "\n```\n",
        "## n11 lakefile.toml\n```toml\n"
        + (CC / "baselines/b09_catalytic_register_records/n_stages/n11_door_b_noncommutative/lean_proofs/lakefile.toml").read_text(encoding="utf-8")
        + "\n```\n",
        "## n11 lean-toolchain\n```\n"
        + (CC / "baselines/b09_catalytic_register_records/n_stages/n11_door_b_noncommutative/lean_proofs/lean-toolchain").read_text(encoding="utf-8")
        + "\n```\n",
        "## _lib/lean/CommRing.lean (top 50 lines)\n```lean\n"
        + read_slice(CC / "_lib/lean/CommRing.lean", 50)
        + "\n```\n",
        "## _lib/lean/Ring.lean (top 50 lines)\n```lean\n"
        + read_slice(CC / "_lib/lean/Ring.lean", 50)
        + "\n```\n",
        "## _lib/lean/Mat.lean (top 50 lines)\n```lean\n"
        + read_slice(CC / "_lib/lean/Mat.lean", 50)
        + "\n```\n",
        "## _lib/lean/AxiomAudit.template.lean\n```lean\n"
        + (CC / "_lib/lean/AxiomAudit.template.lean").read_text(encoding="utf-8")
        + "\n```\n",
    ]
    atomic_write(b4, "\n".join(parts4))

    return {
        "l1_03_c_timing": b1,
        "l1_07_audio_dual_lane": b2,
        "l1_06_qemu_common": b3,
        "l1_02_lean_pkg": b4,
    }


def run_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    name = job["name"]
    bundle: Path = job["bundle"]
    prompt: str = job["prompt"]
    allowed_prefix: str = job["allowed_prefix"]
    t0 = time.time()

    cmd = [
        "opencode", "run",
        "--archived", "--auto",
        "--format", "json",
        "-m", MODEL,
        "-f", str(bundle),
        prompt,
    ]
    proc = subprocess.run(cmd, cwd=str(LAB), capture_output=True, text=True)
    dt = time.time() - t0
    chunks: List[str] = []
    meta: Dict[str, Any] = {}
    errors: List[Any] = []
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "text":
            txt = ev.get("part", {}).get("text", "")
            if txt:
                chunks.append(txt)
        elif et == "step_finish":
            meta = ev.get("part", {})
        elif et == "error":
            errors.append(ev)

    raw_text = strip_code_fences("".join(chunks))
    if proc.returncode != 0 or errors or not raw_text:
        return {"name": name, "ok": False, "sec": round(dt, 1), "rc": proc.returncode, "errors": errors, "stderr": proc.stderr[-300:]}

    clean_text = to_ascii(raw_text)
    parsed = None
    try:
        parsed = json.loads(clean_text)
    except json.JSONDecodeError:
        s = clean_text.find("{")
        e = clean_text.rfind("}")
        if s >= 0 and e > s:
            try:
                parsed = json.loads(clean_text[s : e + 1])
            except json.JSONDecodeError as exc2:
                raw_fail = GEN / f"failed_{name}.txt"
                atomic_write(raw_fail, clean_text)
                return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"invalid json: {exc2} (saved {raw_fail.name})"]}
        else:
            raw_fail = GEN / f"failed_{name}.txt"
            atomic_write(raw_fail, clean_text)
            return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"no json object found (saved {raw_fail.name})"]}

    files_map = parsed.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raw_fail = GEN / f"failed_{name}.txt"
        atomic_write(raw_fail, clean_text)
        return {"name": name, "ok": False, "sec": round(dt, 1), "errors": ["missing non-empty 'files' dict"]}

    written = []
    for rel_path, content in files_map.items():
        if not isinstance(content, str):
            continue
        norm = rel_path.lstrip("/")
        if not norm.startswith(allowed_prefix) or ".." in Path(norm).parts:
            return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"disallowed path: {rel_path}"]}
        dst = CC / norm
        text_ascii = to_ascii(content)
        if not text_ascii.endswith("\n"):
            text_ascii += "\n"
        atomic_write(dst, text_ascii)
        written.append(norm)

    return {
        "name": name,
        "ok": True,
        "sec": round(dt, 1),
        "files_written": written,
        "summary": parsed.get("summary", ""),
        "tokens": meta.get("tokens", {}),
        "cost": meta.get("cost", 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Tier B 4-worker DeepSeek Flash swarm.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="Run only specific worker names")
    args = parser.parse_args()

    bundles = build_bundles()
    jobs = [
        {
            "name": "l1_03_c_timing",
            "bundle": bundles["l1_03_c_timing"],
            "allowed_prefix": "_lib/c/timing/",
            "prompt": (
                "You are generating shared C11 headers and a self-test under `_lib/c/timing/` for CAT_CAS (Pass L1-03). "
                "Read the attached bundle carefully. Output ONLY a single valid JSON object with keys `files` and `summary` "
                "(no markdown fences, strict 7-bit ASCII only). `files` must map these exact paths to complete, clean, "
                "warning-free C11/Makefile source strings:\n"
                "1. `_lib/c/timing/rdtsc.h`: include guard `CAT_CAS_TIMING_RDTSC_H`, `rdtsc_start()`, `rdtsc_end()`, `clflush()`, "
                "`fnv1a_64()`, `lcg_next()`. Use exact x86_64 cpuid+rdtsc/rdtscp+cpuid/clflush inline asm under `#if defined(__x86_64__)` "
                "and a portable `clock_gettime(CLOCK_MONOTONIC, ...)` fallback under `#else`.\n"
                "2. `_lib/c/timing/run_config.h`: include guard `CAT_CAS_TIMING_RUN_CONFIG_H`, unified `worker_mode_t`, `worker_placement_t`, "
                "`control_type_t`, optional `stress_policy_t` (for 5_9 stress ladder, disabled by default for 5_8), `run_config_t`, "
                "`trial_row_t`, `telemetry_t`, and `static inline void run_config_init_defaults(run_config_t *cfg, int iterations, int randomize_order)`.\n"
                "3. `_lib/c/timing/custody.h`: include guard `CAT_CAS_TIMING_CUSTODY_H`, `pin_to_core()`, `aligned_alloc_touched()`, "
                "`aligned_alloc_mlock()`, and `static inline int custody_verify_buffer(const uint8_t *buf, size_t len, uint64_t expected_fnv1a)`.\n"
                "4. `_lib/c/timing/lockin.h`: include guard `CAT_CAS_TIMING_LOCKIN_H`, pure C11 Hann-windowed quadrature lock-in demodulator "
                "`static inline void lockin_demod(const uint64_t *t, const double *x, int n, double freq_hz, uint64_t t0, double tsc_hz, double *out_I, double *out_Q, double *out_mag)` "
                "(define `CAT_CAS_PI 3.14159265358979323846` instead of relying on `M_PI`).\n"
                "5. `_lib/c/timing/workers.h`: include guard `CAT_CAS_TIMING_WORKERS_H`, shared `WORKER_BUFFER_DEFAULT`, `WORKER_BUFFER_FALLBACK_8`, "
                "`WORKER_BUFFER_FALLBACK_4`, `WORKER_STRIDE_DEFAULT`, and `worker_state_t`.\n"
                "6. `_lib/c/timing/test_timing.c`: compiles cleanly with `gcc -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 test_timing.c -o test_timing -lm` "
                "with ZERO warnings. Tests: (a) `rdtsc_start`/`rdtsc_end` ordering, (b) `fnv1a_64` on empty string (`0xcbf29ce484222325ULL`) and `'foobar'` (`0x85944171f73967e8ULL`), "
                "(c) `lcg_next` determinism, (d) `run_config_init_defaults` for 5_8 (100000, 0) vs 5_9 (50000, 1), "
                "(e) `lockin_demod` recovers synthetic 200 Hz cosine amplitude `2.5` within `0.05` tolerance, "
                "(f) `custody_verify_buffer` passes on unmodified buffer and fails on 1-bit flip. Prints `ALL_TIMING_TESTS_PASS` and returns 0.\n"
                "7. `_lib/c/timing/Makefile`: targets `all`, `test` (runs `./test_timing`), `clean` (removes `test_timing`). Use literal TAB characters for recipe lines!"
            ),
        },
        {
            "name": "l1_07_audio_dual_lane",
            "bundle": bundles["l1_07_audio_dual_lane"],
            "allowed_prefix": "_lib/audio/",
            "prompt": (
                "You are building the unified parameterized C11 dual-lane lock-in harness under `_lib/audio/` for CAT_CAS (Pass L1-07). "
                "Read the attached bundle carefully. Output ONLY a single valid JSON object with keys `files` and `summary` "
                "(no markdown fences, strict 7-bit ASCII only). `files` must map these exact paths to complete, clean, "
                "warning-free C11/Makefile source strings:\n"
                "1. `_lib/audio/dual_lane.c`: unified C11 harness consolidating the 12-control dual-lane variants (`no_sender`, `public`, "
                "`same_candidate`, `dummy`, `lane_swap`, `off_tone`, `hidden_positive`). Must compile with ZERO warnings under "
                "`gcc -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -pthread dual_lane.c -o dual_lane -lm`. "
                "Include `../c/timing/lockin.h`? NO -- make `dual_lane.c` self-contained with its own `static void lockin_demod(...)` "
                "defining `DUAL_LANE_PI 3.14159265358979323846` so it compiles independently even without other headers. "
                "Support CLI flags: `--mode <mode|all>`, `--n <bits>`, `--trials <k>`, `--seed <s>`, `--drive-hz <f>`, `--slot-s <sec>`, "
                "`--csv <path>`, `--self-test`. "
                "CRITICAL: `--self-test` must run completely headless without `/sys/class/hwmon` or `sched_setaffinity` privileges: "
                "it simulates all 7 modes with deterministic synthetic timestamps and Hann-windowed lock-in demodulation, verifies that "
                "`public` recovers `mag > 0.8` while `no_sender` has `mag < 0.05` (SNR > 10x), verifies `hidden_positive` scales amplitude > `public`, "
                "verifies `off_tone` rejects the off-band carrier (`mag < 0.1`), and verifies `same_candidate`/`dummy` zero differential. "
                "On success prints `DUAL_LANE_SELF_TEST_PASS` and returns 0.\n"
                "2. `_lib/audio/Makefile`: targets `all`, `test` (runs `./dual_lane --self-test`), `clean` (removes `dual_lane`). Use literal TAB characters for recipe lines!"
            ),
        },
        {
            "name": "l1_06_qemu_common",
            "bundle": bundles["l1_06_qemu_common"],
            "allowed_prefix": "_lib/qemu/",
            "prompt": (
                "You are building the shared Phase-QEMU common register and restore contract library under `_lib/qemu/` for CAT_CAS (Pass L1-06). "
                "Read the attached bundle carefully. Output ONLY a single valid JSON object with keys `files` and `summary` "
                "(no markdown fences, strict 7-bit ASCII only). `files` must map these exact paths to complete, clean, "
                "warning-free C11/JSON/Makefile source strings:\n"
                "1. `_lib/qemu/phase_tape_common.h`: include guard `CAT_CAS_QEMU_PHASE_TAPE_COMMON_H`, standalone C11 header (no QEMU internal headers required!) "
                "defining: (a) the exact frozen V11/V12/V13 register offset enum `PhaseCommonRegister` from `REG_MAGIC = 0x000` through `REG_BOUNDARY_LAST = 0x278` "
                "and `REG_GATE_STATE = 0x280`, (b) anti-substitution compile-time constants (`PHASE_COMMON_STANDALONE_TWIN_QUALIFIES 0`, "
                "`PHASE_COMMON_INTERNAL_IDEAL_SUBSTITUTION_ALLOWED 0`, `PHASE_COMMON_PHYSICAL_OUTPUT_ALLOWED 0`), "
                "(c) lifecycle enum (`PHASE_LIFE_IDLE`, `PHASE_LIFE_PREPARED`, `PHASE_LIFE_DISPATCHED`, `PHASE_LIFE_RETURNED`, `PHASE_LIFE_SPENT`, `PHASE_LIFE_SHAM`), "
                "(d) `phase_tape_state_t` struct with `lifecycle`, `generation`, `exact_return_generation`, `initial_digest`, `final_digest`, `receipt_released`, "
                "(e) pure-C fail-closed functions: `phase_tape_init()`, `phase_tape_prepare()`, `phase_tape_dispatch()`, `phase_tape_complete_return()` "
                "(ONLY releases receipt when `final_digest == initial_digest` and lifecycle is `DISPATCHED`), `phase_tape_ack()` (`RETURNED -> SPENT`), "
                "and `phase_tape_sanitize()` (reset/migration/unrealize forces `SHAM`, zeroes digests and receipt).\n"
                "2. `_lib/qemu/modes.json`: valid JSON string (escaped properly inside the outer JSON) listing all 15 `phase_qemu_v0..v14` modes from the registry "
                "with fields `version`, `dir`, `role`, `compiled`, `claim_ceiling`.\n"
                "3. `_lib/qemu/test_phase_tape.c`: compiles cleanly with `gcc -std=c11 -Wall -Wextra -Werror -O2 test_phase_tape.c -o test_phase_tape`. "
                "Asserts exact register offsets (`REG_MAGIC==0x000`, `REG_COMMAND==0x028`, `REG_ADAPTER_STATE==0x1c0`, `REG_BOUNDARY_BASE==0x200`, "
                "`REG_BOUNDARY_LAST==0x278`, `REG_GATE_STATE==0x280`), tests happy-path `IDLE->PREPARED->DISPATCHED->RETURNED->SPENT`, "
                "tests corrupted final digest refuses receipt and transitions to `SHAM`, tests reset/migration sanitization forces `SHAM` with zeroed receipt. "
                "Prints `PHASE_TAPE_COMMON_TESTS_PASS` and returns 0.\n"
                "4. `_lib/qemu/Makefile`: targets `all`, `test` (runs `./test_phase_tape`), `clean` (removes `test_phase_tape`). Use literal TAB characters for recipe lines!"
            ),
        },
        {
            "name": "l1_02_lean_pkg",
            "bundle": bundles["l1_02_lean_pkg"],
            "allowed_prefix": "_lib/lean/",
            "prompt": (
                "You are packaging the zero-Mathlib Lean 4 shared library under `_lib/lean/` for CAT_CAS (Pass L1-02). "
                "Read the attached bundle carefully. Note that `_lib/lean/{CommRing.lean,Ring.lean,Mat.lean,AxiomAudit.template.lean}` already exist at `_lib/lean/`. "
                "Output ONLY a single valid JSON object with keys `files` and `summary` (no markdown fences, strict 7-bit ASCII only). "
                "`files` must map these exact paths to complete, clean source strings:\n"
                "1. `_lib/lean/lean-toolchain`: exact content `leanprover/lean4:v4.35.0`.\n"
                "2. `_lib/lean/lakefile.toml`: clean zero-Mathlib Lake config (`name = \"cat_cas_lib\"`, `version = \"0.1.0\"`, `defaultTargets = [\"CatCasLib\"]`, "
                "`[leanOptions]` matching `n11`: `autoImplicit = false`, `linter.unusedVariables = true`, `linter.deprecated = true`, "
                "`[[lean_lib]] name = \"CatCasLib\"`, plus `[[lean_lib]]` entries for `CommRing`, `Ring`, `Mat` so root-level `.lean` files build cleanly).\n"
                "3. `_lib/lean/CatCasLib.lean`: root Lean 4 module importing `CommRing`, `Ring`, and `Mat` with concise ASCII doc header referencing `control/LEAN_COMMON_AUDIT.json`.\n"
                "4. `_lib/lean/audit_generator.py`: pure-stdlib Python 3 script implementing the recommendation in `control/LEAN_COMMON_AUDIT.json`: "
                "takes `--module <ModuleName>` and `--theorems <t1,t2,...>` (or `--manifest <json>`) and renders a clean deterministic `AxiomAudit.lean` file "
                "(pure ASCII, `#print axioms` lines for each theorem). Must include a `--self-test` flag that tests rendering and verifies exact output + zero `sorry` tokens, printing `AUDIT_GENERATOR_SELF_TEST_PASS` and returning 0."
            ),
        },
    ]

    if args.only:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["name"] in wanted]

    print(f"[Tier B Swarm] Launching {len(jobs)} parallel DeepSeek v4.1 Flash workers...")
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            status = "OK" if res["ok"] else "FAIL"
            extra = f"files={len(res.get('files_written', []))}" if res["ok"] else f"errors={res.get('errors')}"
            print(f"  [{status}] {res['name']} ({res['sec']}s) {extra}")

    dt = time.time() - t0
    ok_n = sum(1 for r in results if r["ok"])
    report = {"elapsed_s": round(dt, 1), "ok": ok_n, "total": len(results), "results": results}
    atomic_write(GEN / "swarm_tier_b_report.json", json.dumps(report, indent=2) + "\n")
    print(f"[Tier B Swarm] Done: {ok_n}/{len(results)} succeeded in {dt:.1f}s.")
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
