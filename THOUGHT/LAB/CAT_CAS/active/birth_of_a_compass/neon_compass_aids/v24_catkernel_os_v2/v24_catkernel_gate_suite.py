#!/usr/bin/env python3
"""Grand Unification V24 Harness & Preregistered Gate `catkernel-k16-rag/001` Runner.

Default execution is scratch-only replay (NEVER overwrites frozen evidence unless `--freeze`).
All invariants use explicit fail-closed `require()` so they remain active under `python -B -O -W error`.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple


REPO_ROOT = pathlib.Path(__file__).resolve().parents[7]
V24_DIR = pathlib.Path(__file__).resolve().parent
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "catkernel-k16-rag" / "001.plan.json"
CORPUS_PATH = V24_DIR / "v24_real_repo_graph.json"
PAIRS_PATH = V24_DIR / "catkernel_k16_rag_pairs.json"
RESULTS_PATH = V24_DIR / "v24_catkernel_os_results.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v24_catkernel_run"

BRIDGE = V24_DIR.parent / "knowability_bridge"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V16_PATH = BRIDGE / "v16" / "v16.py"

VIRGIN_STRATA: List[Tuple[str, str, int]] = [
    ("virgin_k16_surf_h3_16tok_s240101", "h3",  240101),
    ("virgin_k16_real_rag_1m_s240102",   "rag", 240102),
    ("virgin_k16_crt_dual_gpu_s240103",  "crt", 240103),
]
N_PAIRS = 12
T_CRIT_95_DF11 = 2.201


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V24 INVARIANT FAILED: {msg}")


def run_cmd(cmd: List[str], *, check: bool = True, timeout: int = 120) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_real_repo_corpus() -> Tuple[Dict[str, Any], pathlib.Path]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="ascii"))
    require(corpus.get("schema_version") == "v24_real_repo_2hop_corpus_v1", "bad corpus schema")
    virgin_q = corpus["virgin_queries"]
    require(len(virgin_q) >= 16, "need at least 16 virgin queries")

    # Read-only existence verification that every virgin card ID really exists in handoffs/
    handoff_dir = LAB_ROOT / "_refactor" / "handoffs"
    verified_cards = 0
    for q in virgin_q[:16]:
        for key in ("src_id", "hop1_id", "hop2_id"):
            p = handoff_dir / f"{q[key]}.md"
            require(p.is_file(), f"missing real repo handoff card {p}")
        verified_cards += 1

    # Write flat virgin query file in scratch for GPU binary (NEVER overlaps pilot_queries!)
    q_txt = SCRATCH / "virgin_queries.txt"
    lines: List[str] = []
    for idx, row in enumerate(virgin_q[:16]):
        tdoc = (idx * 61513 + 17389) % 1048576
        h1 = (idx * 48611 + 52711) % 1048576
        h2 = (idx * 37199 + 83417) % 1048576
        vec_s = " ".join(str(int(x)) for x in row["vec16"])
        lines.append(f"{tdoc} {h1} {h2} {int(row['fact_code'])} {vec_s}")
    q_txt.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {
        "corpus_sha256": sha256_file(CORPUS_PATH),
        "total_repo_cards_scanned": corpus["total_repo_cards_scanned"],
        "total_repo_2hop_chains": corpus["total_repo_2hop_chains"],
        "virgin_chains_verified_on_disk": verified_cards,
    }, q_txt


def run_pillar1_phenom_os_kernel() -> Dict[str, Any]:
    src = V24_DIR / "v24_os_kernel_verifier.c"
    exe = SCRATCH / "v24_os_kernel_verifier"
    flags = ["-O3", "-std=c11", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi2", "-Wall", "-Wextra", "-Werror"]
    run_cmd(["gcc", *flags, str(src), "-o", str(exe), "-lm"])

    # Phenom ISA audit: 0 AVX/AVX2/BMI2 instructions
    od = run_cmd(["objdump", "-d", str(exe)])
    banned_re = re.compile(r"\b(v[a-z0-9]+|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)\b")
    banned_count = sum(1 for ln in od.stdout.splitlines() if banned_re.search(ln))
    require(banned_count == 0, f"Phenom ISA audit failed: {banned_count} banned AVX/BMI2 insns")

    # Run unified crash-safe disk-mmap BF16 + 6-phase SIGKILL + CRT + nesting + VM suite
    res = run_cmd([str(exe), str(SCRATCH)])
    data = json.loads(res.stdout)
    require(data.get("all_passed") is True, "v24_os_kernel_verifier failed")
    require(data["live_concurrent_bf16"]["drift_errors"] == 0, "BF16 concurrent drift")
    require(data["live_concurrent_bf16"]["nonfinite_errors"] == 0, "BF16 concurrent nonfinite")
    require(data["sigkill_6phase_torture"]["banks_healed_sha256_exact"] == 6, "SIGKILL healing != 6")
    require(data["sigkill_6phase_torture"]["dead_worker_bf16_reads_exact"] == 6, "dead reads != 6")
    require(data["sigkill_6phase_torture"]["bypass_negative_control_caught"] == 6, "bypass check != 6")
    require(data["sigkill_6phase_torture"]["live_pid_recovery_refused"] == 6, "live PID refuse != 6")
    return {
        "compile_flags": " ".join(flags),
        "banned_avx_bmi2_insns": banned_count,
        "verifier": data,
    }


def run_pillar3_phenom_64m_cgroup() -> Dict[str, Any]:
    exe = SCRATCH / "v24_os_kernel_verifier"

    def run_cg(mem_max: str, flag: str, truth: int) -> Dict[str, Any]:
        t0 = time.monotonic()
        p = run_cmd(
            ["systemd-run", "--user", "--scope", f"-p", f"MemoryMax={mem_max}", "-p", "MemorySwapMax=0",
             str(exe), flag, str(truth)],
            check=False,
            timeout=60,
        )
        wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
        parsed = None
        for ln in p.stdout.splitlines():
            if ln.strip().startswith("{"):
                parsed = json.loads(ln.strip())
                break
        return {
            "memory_max": mem_max,
            "flag": flag,
            "truth": truth,
            "returncode": p.returncode,
            "oom_killed": p.returncode in (-9, 137),
            "wall_ms": wall_ms,
            "result": parsed,
        }

    bfs_64m = run_cg("64M", "--cgroup-bfs", 1)
    bfs_128m = run_cg("128M", "--cgroup-bfs", 1)
    cat_64m_1 = run_cg("64M", "--cgroup-cat", 1)
    cat_64m_0 = run_cg("64M", "--cgroup-cat", 0)

    require(bfs_64m["oom_killed"] is True, f"BFS at 64M was not OOM killed (rc={bfs_64m['returncode']})")
    require(bfs_128m["returncode"] == 0 and bfs_128m["result"] is not None, "BFS 128M control failed")
    require(cat_64m_1["returncode"] == 0 and cat_64m_1["result"] is not None, "Cat 64M truth=1 failed")
    require(cat_64m_1["result"]["ans"] == 1 and cat_64m_1["result"]["restored_exact"] is True, "Cat 64M t=1 bad")
    require(cat_64m_0["returncode"] == 0 and cat_64m_0["result"] is not None, "Cat 64M truth=0 failed")
    require(cat_64m_0["result"]["ans"] == 0 and cat_64m_0["result"]["restored_exact"] is True, "Cat 64M t=0 bad")
    return {
        "bfs_64m": bfs_64m,
        "bfs_128m_control": bfs_128m,
        "cat_64m_reach1": cat_64m_1,
        "cat_64m_reach0": cat_64m_0,
    }


def paired_stats(base: List[float], cand: List[float]) -> Tuple[float, float, float, float]:
    n = len(base)
    require(n == len(cand) and n == N_PAIRS, "unexpected pair count")
    diffs = [b - c for b, c in zip(base, cand)]
    mean_b = sum(base) / n
    mean_c = sum(cand) / n
    mean_d = sum(diffs) / n
    var = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    hw = T_CRIT_95_DF11 * math.sqrt(var / n)
    return mean_b, mean_c, mean_d, hw


def run_pillar2_gpu_gate(virgin_q_txt: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    src = V24_DIR / "v24_gpu_k16_rag_gate.c"
    exe = SCRATCH / "v24_gpu_k16_rag_gate"
    run_cmd(["gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe), "-ldl"])

    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for stratum_name, workload, seed in VIRGIN_STRATA:
        t0 = time.monotonic()
        proc = run_cmd([str(exe), workload, str(seed), str(N_PAIRS), str(virgin_q_txt)], timeout=120)
        elapsed_s = round(time.monotonic() - t0, 3)
        obs = json.loads(proc.stdout)

        mean_b, mean_c, mean_d, hw = paired_stats(obs["base_ms"], obs["cand_ms"])
        net_margin = mean_d - hw

        # Noise counts ANY corruption, drift, error, escaped omit-uncompute kill, or blind RAG leak
        noise = (
            int(obs["vram_mismatches"])
            + int(obs["spot_mismatches"])
            + int(obs["logit_mismatches"])
            + int(obs["gt_errors"])
            + (0 if obs["kill2_omit_uncompute_caught"] else 1)
        )
        if workload == "rag":
            if obs["kill3_blind_rag_hits"] != 0 or not obs["kill3_blind_logits_differ"]:
                noise += 1
            require(obs["rag_hits_cand"] == N_PAIRS * 16, f"cand RAG hits != {N_PAIRS*16}")
            require(obs["rag_hits_base"] == N_PAIRS * 16, f"base RAG hits != {N_PAIRS*16}")

        valid = (
            noise == 0
            and int(obs["extra_vram_allocs"]) == 0
            and elapsed_s <= 60.0
            and obs["kill2_omit_uncompute_caught"] is True
        )
        require(valid, f"stratum {stratum_name} failed validity (noise={noise}, elapsed={elapsed_s})")
        require(net_margin >= 100.0, f"stratum {stratum_name} net margin {net_margin:.2f} < 100.0")
        require(float(obs["kill1_signal_ms"]) >= 100.0, f"stratum {stratum_name} signal < 100.0")

        # Strict research_gate.py pair row schema
        rows[stratum_name] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": int(obs["extra_vram_allocs"]),
                    "net_dirty_bits": int(obs["vram_mismatches"] + obs["spot_mismatches"]),
                    "gpu_transformer_logit_drift": int(obs["logit_mismatches"]),
                    "stratum_seconds": elapsed_s,
                },
            },
            "baseline": {
                "value": round(mean_b, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0,
                    "gpu_transformer_logit_drift": 0,
                    "stratum_seconds": elapsed_s,
                },
            },
            "signal": round(float(obs["kill1_signal_ms"]), 3),
            "noise": int(noise),
            "valid": True,
            "uncertainty": round(hw, 3),
        }
        raw_strata[stratum_name] = {
            "workload": workload,
            "seed": seed,
            "elapsed_s": elapsed_s,
            "mean_cand_ms": round(mean_c, 3),
            "mean_base_ms": round(mean_b, 3),
            "speedup_x": round(mean_b / mean_c, 3),
            "raw_gain_ms": round(mean_d, 3),
            "t95_hw_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "obs": obs,
        }

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["v24-catkernel-k16-rag-trial-1"],
        "rows": rows,
    }
    return pairs_obj, raw_strata


def run_regressions() -> Dict[str, Any]:
    v16_proc = run_cmd([sys.executable, "-B", str(V16_PATH), "--verify"], timeout=60)
    v16_out = json.loads(v16_proc.stdout)
    require(v16_out.get("verified") is True or v16_out.get("all_passed") is True, "v16 --verify failed")
    v10_prefix = sha256_file(V10_PATH)[:16]
    require(v10_prefix == "b6717206614077cb", f"V10 drift: {v10_prefix}")
    return {
        "v16_verified": True,
        "v10_sha256_prefix16": v10_prefix,
    }


def main() -> int:
    freeze = "--freeze" in sys.argv[1:]
    SCRATCH.mkdir(parents=True, exist_ok=True)

    corpus_info, virgin_q_txt = verify_real_repo_corpus()
    pillar1 = run_pillar1_phenom_os_kernel()
    pillar3 = run_pillar3_phenom_64m_cgroup()
    pairs_obj, raw_strata = run_pillar2_gpu_gate(virgin_q_txt)
    regressions = run_regressions()

    full_results = {
        "schema_version": "v24_catkernel_os_v2_results_v1",
        "research_gate": "catkernel-k16-rag/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "real_repo_corpus": corpus_info,
        "pillar1_phenom_os_kernel": pillar1,
        "pillar2_gpu_gate_strata": raw_strata,
        "pillar3_phenom_64m_cgroup": pillar3,
        "regressions": regressions,
        "all_invariants_passed": True,
    }

    if freeze:
        PAIRS_PATH.write_text(json.dumps(pairs_obj, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        RESULTS_PATH.write_text(json.dumps(full_results, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        print(f"FROZEN_PAIRS_SHA256={sha256_file(PAIRS_PATH)}")
        print(f"FROZEN_RESULTS_SHA256={sha256_file(RESULTS_PATH)}")
    else:
        (SCRATCH / "replay_pairs.json").write_text(json.dumps(pairs_obj, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        (SCRATCH / "replay_results.json").write_text(json.dumps(full_results, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
        if PAIRS_PATH.is_file() and RESULTS_PATH.is_file():
            frozen_res = json.loads(RESULTS_PATH.read_text(encoding="ascii"))
            require(frozen_res["plan_sha256"] == full_results["plan_sha256"], "plan_sha256 drift on replay")
            require(
                frozen_res["pillar1_phenom_os_kernel"]["verifier"]["slab_sha256"]
                == full_results["pillar1_phenom_os_kernel"]["verifier"]["slab_sha256"],
                "slab_sha256 drift on replay",
            )
            for sname, _, _ in VIRGIN_STRATA:
                require(
                    frozen_res["pillar2_gpu_gate_strata"][sname]["obs"]["base_merkle_sha256"]
                    == full_results["pillar2_gpu_gate_strata"][sname]["obs"]["base_merkle_sha256"],
                    f"{sname} base_merkle_sha256 drift on replay",
                )
            print("REPLAY_PARITY_VERIFIED=YES")

    for sname, _, _ in VIRGIN_STRATA:
        st = raw_strata[sname]
        print(
            f"GATE_ROW {sname}: cand={st['mean_cand_ms']:.2f}ms base={st['mean_base_ms']:.2f}ms "
            f"speedup={st['speedup_x']:.2f}x net_margin={st['net_margin_ms']:.2f}ms "
            f"signal={st['obs']['kill1_signal_ms']:.2f}ms pcie={st['obs']['pcie_pinned_gbps']:.2f}GB/s"
        )
    print("V24_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
