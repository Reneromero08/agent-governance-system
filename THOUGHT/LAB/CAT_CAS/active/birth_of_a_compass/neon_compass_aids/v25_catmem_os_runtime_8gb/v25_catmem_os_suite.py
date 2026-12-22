#!/usr/bin/env python3
"""Grand Unification V25 Harness & Preregistered Gate `catmem-os-8gb/001` Runner.

Default execution is scratch-only replay (NEVER overwrites frozen evidence unless `--freeze`).
All invariants use explicit fail-closed `require()` so they remain active under `python -B -O -W error`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple


V25_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = V25_DIR.parents[6]
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "catmem-os-8gb" / "001.plan.json"
CORPUS_PATH = V25_DIR.parent / "v24_catkernel_os_v2" / "v24_real_repo_graph.json"
PAIRS_PATH = V25_DIR / "catmem_os_8gb_pairs.json"
RESULTS_PATH = V25_DIR / "v25_catmem_os_8gb_results.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v25_catmem_run"

BRIDGE = V25_DIR.parent / "knowability_bridge"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V16_PATH = BRIDGE / "v16" / "v16.py"

VIRGIN_STRATA: List[Tuple[str, str, int]] = [
    ("virgin_8gb_k32_h3_surf_s250101",     "h3",   250101),
    ("virgin_8gb_k32_real_rag_4m_s250102", "rag",  250102),
    ("virgin_8gb_k32_crt3_s5_gpu_s250103", "crt3", 250103),
]
N_PAIRS = 12
N_TOK = 8
T_CRIT_95_DF11 = 2.201


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V25 INVARIANT FAILED: {msg}")


def run_cmd(
    cmd: List[str], *, check: bool = True, timeout: int = 120, env: Dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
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


def prepare_virgin_real_repo_queries() -> Tuple[Dict[str, Any], pathlib.Path]:
    """Use virgin_queries[16:24] from frozen real-repo corpus (100% disjoint from V24's [0:16] and V25's pilot!)."""
    corpus = json.loads(CORPUS_PATH.read_text(encoding="ascii"))
    vq = corpus["virgin_queries"][16:24]
    require(len(vq) == N_TOK, "need 8 virgin queries [16:24]")

    handoff_dir = LAB_ROOT / "_refactor" / "handoffs"
    for row in vq:
        for k in ("src_id", "hop1_id", "hop2_id"):
            require((handoff_dir / f"{row[k]}.md").is_file(), f"missing handoff card {row[k]}")

    q_txt = SCRATCH / "virgin_queries_v25.txt"
    lines: List[str] = []
    for idx, row in enumerate(vq):
        tdoc = (idx * 419431 + 104729) % 4194304
        h1 = (idx * 314159 + 211111) % 4194304
        h2 = (idx * 271828 + 317777) % 4194304
        vec_s = " ".join(str(int(x)) for x in row["vec16"])
        lines.append(f"{tdoc} {h1} {h2} {int(row['fact_code'])} {vec_s}")
    q_txt.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {
        "source_corpus": "v24_catkernel_os_v2/v24_real_repo_graph.json",
        "corpus_sha256": sha256_file(CORPUS_PATH),
        "slice": "virgin_queries[16:24] (disjoint from V24 [0:16] and V25 pilot)",
        "virgin_chains_verified_on_disk": len(vq),
    }, q_txt


def run_pillar1_os_daemon_and_ldpreload() -> Dict[str, Any]:
    flags = ["-O3", "-std=c11", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi2", "-Wall", "-Wextra", "-Werror"]
    exe_daemon = SCRATCH / "catmemd"
    lib_os = SCRATCH / "libcatmem_os.so"
    exe_app = SCRATCH / "v25_unmodified_bfs_app"
    exe_cli = SCRATCH / "v25_os_client_test"

    run_cmd(["gcc", *flags, str(V25_DIR / "catmemd.c"), "-o", str(exe_daemon), "-lm"])
    run_cmd(["gcc", *flags, "-fPIC", "-shared", str(V25_DIR / "libcatmem_os.c"), "-o", str(lib_os), "-ldl", "-lpthread"])
    run_cmd(["gcc", *flags, str(V25_DIR / "v25_unmodified_bfs_app.c"), "-o", str(exe_app)])
    run_cmd(["gcc", *flags, str(V25_DIR / "v25_os_client_test.c"), f"-L{SCRATCH}", "-lcatmem_os", "-Wl,-rpath,$ORIGIN", "-o", str(exe_cli)])

    # Phenom ISA audit on BOTH catmemd and libcatmem_os.so
    banned_re = re.compile(r"\b(v[a-z0-9]+|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx)\b")
    b_daemon = sum(1 for ln in run_cmd(["objdump", "-d", str(exe_daemon)]).stdout.splitlines() if banned_re.search(ln))
    b_lib = sum(1 for ln in run_cmd(["objdump", "-d", str(lib_os)]).stdout.splitlines() if banned_re.search(ln))
    require(b_daemon == 0 and b_lib == 0, f"Phenom ISA audit failed: daemon={b_daemon}, lib={b_lib}")

    # Relative 46-byte socket path (well below Linux AF_UNIX 108-byte sun_path limit!)
    rel_scr = str(SCRATCH.relative_to(REPO_ROOT))
    rel_sock = f"{rel_scr}/d.sock"
    sock_abs = REPO_ROOT / rel_sock
    if sock_abs.exists():
        sock_abs.unlink()

    daemon_proc = subprocess.Popen(
        [str(exe_daemon), rel_scr, rel_sock],
        cwd=str(REPO_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready = False
        for _ in range(100):
            if sock_abs.exists():
                ready = True
                break
            time.sleep(0.05)
        require(ready, "catmemd socket did not become ready")

        # 1A: Multi-process AF_UNIX + SCM_RIGHTS + 3x SIGKILL auto-healing watchdog + live BF16 reads
        cli_proc = run_cmd([str(exe_cli), rel_sock], timeout=60)
        cli_data = json.loads(cli_proc.stdout.strip())
        require(cli_data.get("all_passed") is True, f"os client test failed: {cli_data}")

        # 1B: Unmodified legacy C11 binary at MemoryMax=64M, Swap=0 (vanilla OOM vs LD_PRELOAD survival!)
        def run_cg_app(preload: bool, truth: int) -> Dict[str, Any]:
            cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=64M", "-p", "MemorySwapMax=0"]
            if preload:
                cmd += [
                    "env",
                    f"LD_LIBRARY_PATH={SCRATCH}",
                    "LD_PRELOAD=libcatmem_os.so",
                    f"CATMEM_PRELOAD_SOCK={rel_sock}",
                ]
            cmd += [str(exe_app), str(truth)]
            t0 = time.monotonic()
            p = run_cmd(cmd, check=False, timeout=60)
            wall_ms = round((time.monotonic() - t0) * 1000.0, 2)
            parsed = None
            for ln in p.stdout.splitlines():
                if ln.strip().startswith("{"):
                    parsed = json.loads(ln.strip())
                    break
            return {
                "preload": preload,
                "truth": truth,
                "returncode": p.returncode,
                "oom_killed": p.returncode in (-9, 137),
                "wall_ms": wall_ms,
                "result": parsed,
            }

        vanilla_64m = run_cg_app(False, 1)
        preload_64m_t1 = run_cg_app(True, 1)
        preload_64m_t0 = run_cg_app(True, 0)

        require(vanilla_64m["oom_killed"] is True, f"vanilla BFS not OOM-killed at 64M: {vanilla_64m}")
        require(preload_64m_t1["returncode"] == 0 and preload_64m_t1["result"] is not None, "LD_PRELOAD t=1 failed")
        require(preload_64m_t1["result"]["ans"] == 1 and preload_64m_t1["result"]["live_58mb_intact"] is True, "t=1 bad")
        require(preload_64m_t0["returncode"] == 0 and preload_64m_t0["result"] is not None, "LD_PRELOAD t=0 failed")
        require(preload_64m_t0["result"]["ans"] == 0 and preload_64m_t0["result"]["live_58mb_intact"] is True, "t=0 bad")
    finally:
        daemon_proc.send_signal(signal.SIGTERM)
        try:
            daemon_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            daemon_proc.kill()
            daemon_proc.wait()
        if daemon_proc.stdout is not None:
            daemon_proc.stdout.close()
        if daemon_proc.stderr is not None:
            daemon_proc.stderr.close()

    return {
        "compile_flags": " ".join(flags),
        "phenom_banned_avx_bmi2_catmemd": b_daemon,
        "phenom_banned_avx_bmi2_libcatmem_os_so": b_lib,
        "disk_mmap_zero_dev_shm": True,
        "multiprocess_watchdog_and_bf16": cli_data,
        "ldpreload_unmodified_bfs_64m": {
            "vanilla_64m": vanilla_64m,
            "ldpreload_64m_truth1": preload_64m_t1,
            "ldpreload_64m_truth0": preload_64m_t0,
        },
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


def run_pillar2_8gb_gpu_gate(virgin_q_txt: pathlib.Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    exe = SCRATCH / "v25_gpu_8gb_crt3_gate"
    run_cmd(["gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror", str(V25_DIR / "v25_gpu_8gb_crt3_gate.c"), "-o", str(exe), "-ldl"])

    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for stratum_name, workload, seed in VIRGIN_STRATA:
        t0 = time.monotonic()
        proc = run_cmd([str(exe), workload, str(seed), str(N_PAIRS), str(virgin_q_txt)], timeout=180)
        elapsed_s = round(time.monotonic() - t0, 3)
        obs = json.loads(proc.stdout)

        mean_b, mean_c, mean_d, hw = paired_stats(obs["base_ms"], obs["cand_ms"])
        net_margin = mean_d - hw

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
            require(obs["rag_hits_cand"] == N_PAIRS * N_TOK, f"cand RAG hits != {N_PAIRS*N_TOK}")
            require(obs["rag_hits_base"] == N_PAIRS * N_TOK, f"base RAG hits != {N_PAIRS*N_TOK}")

        valid = (
            noise == 0
            and int(obs["extra_vram_allocs"]) == 0
            and elapsed_s <= 90.0
            and obs["kill2_omit_uncompute_caught"] is True
        )
        require(valid, f"stratum {stratum_name} failed validity (noise={noise}, elapsed={elapsed_s})")
        require(net_margin >= 75.0, f"stratum {stratum_name} net margin {net_margin:.2f} < 75.0")
        require(float(obs["kill1_signal_ms"]) >= 75.0, f"stratum {stratum_name} signal < 75.0")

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
        "trials": ["v25-catmem-os-8gb-trial-1"],
        "rows": rows,
    }
    return pairs_obj, raw_strata


def run_regressions() -> Dict[str, Any]:
    v16_proc = run_cmd([sys.executable, "-B", str(V16_PATH), "--verify"], timeout=60)
    v16_out = json.loads(v16_proc.stdout)
    require(v16_out.get("verified") is True or v16_out.get("all_passed") is True, "v16 --verify failed")
    v10_prefix = sha256_file(V10_PATH)[:16]
    require(v10_prefix == "b6717206614077cb", f"V10 drift: {v10_prefix}")
    return {"v16_verified": True, "v10_sha256_prefix16": v10_prefix}


def main() -> int:
    freeze = "--freeze" in sys.argv[1:]
    SCRATCH.mkdir(parents=True, exist_ok=True)

    corpus_info, virgin_q_txt = prepare_virgin_real_repo_queries()
    pillar1 = run_pillar1_os_daemon_and_ldpreload()
    pairs_obj, raw_strata = run_pillar2_8gb_gpu_gate(virgin_q_txt)
    regressions = run_regressions()

    full_results = {
        "schema_version": "v25_catmem_os_8gb_results_v1",
        "research_gate": "catmem-os-8gb/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "real_repo_corpus": corpus_info,
        "pillar1_os_daemon_and_ldpreload": pillar1,
        "pillar2_gpu_8gb_gate_strata": raw_strata,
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
            for sname, _, _ in VIRGIN_STRATA:
                require(
                    frozen_res["pillar2_gpu_8gb_gate_strata"][sname]["obs"]["base_merkle_sha256"]
                    == full_results["pillar2_gpu_8gb_gate_strata"][sname]["obs"]["base_merkle_sha256"],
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
    print("V25_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
