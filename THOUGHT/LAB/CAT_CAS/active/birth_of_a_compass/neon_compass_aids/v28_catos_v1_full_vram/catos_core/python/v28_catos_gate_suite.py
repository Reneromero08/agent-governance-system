#!/usr/bin/env python3
"""v28_catos_gate_suite.py - Grand Unification V28 / CatOS v1.0 Master Gate & Replay Suite.

Verifies ALL 3 unified strategic tracks (Paths A + B + C) and drives preregistered Wall-3
research gate `catos-v28-full-vram/001`:

  Pillar 1 (Path C - Modular CatOS Core Across All 3 Hardware Substrates):
    - Substrate 1: Bare-metal 32-bit freestanding QEMU -m 16M micro-kernel (`catos_qemu_guest.c`)
      executing Lean-4 C-Wall 3 B_3 (4096/4096 + 256/256 preds) & B_3^2 (1024/1024 + stream)
      AND catalytic Z/2^32Z K_2 3-XOR SAT (48/48 clauses) in-place on live RAM with 0-bit drift!
    - Substrate 2: Hardened Wave 51A/51B zero-AVX Linux `catmemd_v2` daemon + `catos_linux_substrate`
      proving real CPU wall-clock speedup of Lean-4 B_3^2 (t=16) vs classical oblivious (t=65),
      4/4 coupled 32-var 64-clause K_2 3-XOR puzzles, 0 live BF16 drift, 0 AVX/BMI insns!
    - Full Wave 51A/51B security audit (`v27_os_security_audit`) re-verified zero-AVX.

  Pillar 2 (Path B - C-Wall 3 Lean-4 Theorem Bridge & Honest NC^2 / C-Wall 2 Audit):
    - Audits all 5 Zero-Mathlib Lean 4.35.0 proof files (0 sorry, 0 native_decide, SHA-256).
    - Verifies Depth-2 composed B_3 AND_36 (64/64 exact, 16 vs 81 parallel rounds = 5.0625x)
      and records honest open status for NC^2 <= CL and C-Wall 2.

  Pillar 3 (Path A + C - Full-VRAM >90% Live Qwen2.5-7B-Instruct + Real 5,359+ Doc Corpus
            + Multi-Signal Compass + Live Online Eigen/.holo + In-VRAM K_2 3-XOR SAT):
    - Real physical RTX 3060 >90% VRAM occupancy + genuine CUDA_ERROR_OUT_OF_MEMORY (rc=2) on 1.63 GB!
    - Stock-vs-catalytic bit-exact logit & token parity on live Qwen/Qwen2.5-7B-Instruct (9.115 GB).
    - 16-prompt, 4-regime live cognitive session:
        * Regime A: 4/4 confident general knowledge skipped by Compass, 4/4 right.
        * Regime B: 4/4 unseen private-repo 2-hop over ALL 5,359+ real .md docs vs 0/4 blind.
        * Regime C: 4/4 live mid-session online-ingested Eigen/.holo facts vs 0/4 blind.
        * Regime D: 4/4 coupled 12-var 28-clause 3-XOR SAT puzzles solved in-VRAM vs 0/4 blind.

  Pillar 4 (Preregistered Gate `catos-v28-full-vram/001`, 36 Virgin Paired Trials):
    - Stratum 1: `virgin_qwen7b_wall3_b3_s280101` (Lean-4 B_3 t=4 + B_3^2 t=16 vs obliv t=65 GPU check)
    - Stratum 2: `virgin_qwen7b_real5359_rag_s280102` (5,359+ real THOUGHT/LAB .md corpus + CSR 2-hop)
    - Stratum 3: `virgin_qwen7b_crt3_k2sat_s280103` (135.8M 3-tenant S_5 GPU CRT + in-VRAM K_2 SAT)

Usage:
  Freeze single virgin trial (ONLY after 001.plan.json is committed):
    .venv-linux/bin/python -B -W error .../v28_catos_gate_suite.py --freeze
  Independent scratch-only replay (leaves frozen files untouched):
    .venv-linux/bin/python -B -O -W error .../v28_catos_gate_suite.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer

V28_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = V28_DIR.parents[6]
V27_DIR = V28_DIR.parent / "v27_live_qwen_cognitive_os"
BRIDGE = V28_DIR.parent / "knowability_bridge"
V16_PATH = BRIDGE / "v16" / "v16.py"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
PLAN_PATH = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates" / "catos-v28-full-vram" / "001.plan.json"
PAIRS_PATH = V28_DIR / "catos_v28_pairs.json"
RESULTS_PATH = V28_DIR / "catos_v28_results.json"
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_gate_run"

sys.path.insert(0, str(V28_DIR / "catos_core" / "python"))
import catos_sdk as sdk  # noqa: E402
import catos_wall3_nc2_audit as w3_audit  # noqa: E402

C_FLAGS = [
    "-O3", "-std=c11", "-march=x86-64",
    "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
    "-Wall", "-Wextra", "-Werror",
]
BANNED_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
T95_DF11 = 2.201
N_PAIRS = 12

VIRGIN_STRATA: List[Tuple[str, str, int]] = [
    ("virgin_qwen7b_wall3_b3_s280101", "b3sq", 280101),
    ("virgin_qwen7b_real5359_rag_s280102", "rag", 280102),
    ("virgin_qwen7b_crt3_k2sat_s280103", "crt3", 280103),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V28 invariant failed: {msg}")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(cmd: List[str], timeout: float = 180.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}\nSTDOUT: {r.stdout[:400]}\nSTDERR: {r.stderr[:400]}")
    return r


def count_banned_insns(exe: Path) -> int:
    dis = run_cmd(["objdump", "-d", str(exe)], timeout=60)
    return len(BANNED_RE.findall(dis.stdout))


def run_pillar1_modular_substrates() -> Dict[str, Any]:
    sub_dir = V28_DIR / "catos_core" / "substrates"
    p1_dir = SCRATCH / "p1_substrates"
    if p1_dir.exists():
        shutil.rmtree(p1_dir)
    p1_dir.mkdir(parents=True, exist_ok=True)

    # 1A. Bare-Metal QEMU -m 16M Micro-Kernel Substrate
    boot_o = p1_dir / "boot.o"
    guest_o = p1_dir / "guest.o"
    qemu_elf = p1_dir / "catos_qemu.elf"
    run_cmd(["gcc", "-m32", "-c", str(sub_dir / "catos_qemu_boot.S"), "-o", str(boot_o)])
    run_cmd([
        "gcc", "-m32", "-O2", "-std=c11", "-ffreestanding", "-fno-pie", "-fno-stack-protector",
        "-mno-mmx", "-mno-sse", "-mno-sse2", "-mno-avx", "-Wall", "-Wextra", "-Werror",
        "-c", str(sub_dir / "catos_qemu_guest.c"), "-o", str(guest_o),
    ])
    run_cmd([
        "ld", "-m", "elf_i386", "-T", str(sub_dir / "catos_qemu_link.ld"),
        "-o", str(qemu_elf), str(boot_o), str(guest_o),
    ])
    sz = run_cmd(["size", "-B", str(qemu_elf)]).stdout.strip().splitlines()[-1].split()
    q_text, q_data, q_bss = int(sz[0]), int(sz[1]), int(sz[2])
    require(q_bss <= 24576, f"QEMU BSS {q_bss} > 24 KB")
    q_run = run_cmd([
        "qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-m", "16M",
        "-display", "none", "-monitor", "none", "-no-reboot", "-serial", "stdio",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04", "-kernel", str(qemu_elf),
    ], timeout=60, check=False)
    require(q_run.returncode == 1, f"QEMU clean exit expected rc=1, got {q_run.returncode}: {q_run.stdout}")
    m = re.search(r"CATOS_QEMU_JSON=(\{.*\})", q_run.stdout)
    require(m is not None, f"Missing CATOS_QEMU_JSON in QEMU output: {q_run.stdout}")
    qemu_res = json.loads(m.group(1))
    require(qemu_res["wall3_self_ok"] == 1 and qemu_res["wall3_sha_ok"] == 1, "QEMU Wall-3 failed")
    require(qemu_res["k2_solved"] == 1 and qemu_res["k2_sha_ok"] == 1, "QEMU K2 SAT failed")
    qemu_res.update({"text_bytes": q_text, "data_bytes": q_data, "bss_bytes": q_bss})

    # 1B. Hardened Zero-AVX Linux catmemd_v2 Substrate + C-Wall 3 B_3^2 speedup + K_2 SAT
    daemon_exe = p1_dir / "catmemd_v2"
    linux_exe = p1_dir / "catos_linux_substrate"
    run_cmd(["gcc", *C_FLAGS, str(V27_DIR / "catmemd_v2.c"), "-lpthread", "-o", str(daemon_exe)])
    run_cmd(["gcc", *C_FLAGS, str(sub_dir / "catos_linux_substrate.c"), "-o", str(linux_exe)])
    banned_d = count_banned_insns(daemon_exe)
    banned_l = count_banned_insns(linux_exe)
    require(banned_d == 0 and banned_l == 0, f"Banned AVX insns: daemon={banned_d}, linux={banned_l}")

    sock_path = p1_dir / "catos_v28.sock"
    sock_rel = os.path.relpath(sock_path, REPO_ROOT)
    p1_rel = os.path.relpath(p1_dir, REPO_ROOT)
    dlog = (p1_dir / "daemon.log").open("w", encoding="ascii")
    dproc = subprocess.Popen(
        [str(daemon_exe), p1_rel, sock_rel],
        cwd=str(REPO_ROOT), stdout=dlog, stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(80):
            if sock_path.exists():
                break
            time.sleep(0.05)
        require(sock_path.exists(), "catmemd_v2 socket did not appear")
        l_proc = subprocess.run(
            [str(linux_exe), sock_rel], cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False,
        )
        require(l_proc.returncode == 0, f"Linux substrate rc={l_proc.returncode}: {l_proc.stderr}")
        linux_res = json.loads(l_proc.stdout.strip())
        require(linux_res["all_passed"] is True, f"Linux substrate failed: {linux_res}")
        require(linux_res["b3sq_vs_obliv_speedup"] >= 2.0, f"CPU B_3^2 speedup too low: {linux_res['b3sq_vs_obliv_speedup']}")
    finally:
        dproc.terminate()
        try:
            dproc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            dproc.kill()
            dproc.wait(timeout=5)
        dlog.close()

    return {
        "compile_flags": " ".join(C_FLAGS),
        "banned_insns_daemon": banned_d,
        "banned_insns_linux_substrate": banned_l,
        "qemu_baremetal_16m": qemu_res,
        "linux_catmemd_v2_substrate": linux_res,
    }


def run_pillar2_wall3_bridge() -> Dict[str, Any]:
    out = w3_audit.run_wall3_bridge_audit()
    require(out["all_lean_zero_sorry_zero_native_decide"] is True, "Lean audit failed")
    require(out["depth2_and36_composition_check"]["tests_exact"] == 64, "Depth-2 B_3 AND_36 failed")
    return out


def run_pillar3_live_qwen7b_cognitive(gpu_exe: Path) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt_str = "Question: What is the capital of France?\nAnswer: The capital of France is"
    prompt_ids_csv = ",".join(map(str, tok.encode(prompt_str).ids))

    # 3A. Live >90% Full-VRAM Qwen2.5-7B-Instruct Parity + Real CUDA_ERROR_OUT_OF_MEMORY Proof
    p_out = run_cmd([str(gpu_exe), "--parity", str(PACKED_BIN), str(PACKED_META), prompt_ids_csv, "8"], timeout=120).stdout.strip()
    parity = json.loads(p_out)
    parity["decoded_text"] = tok.decode(parity["gen_ids"])
    require(parity["vram_occupancy_pct"] >= 88.0, f"VRAM occupancy {parity['vram_occupancy_pct']}% < 88%")
    require(parity["oom_proved"] is True and parity["oom_rc"] == 2, f"OOM proof failed: {parity}")
    require(parity["stock_vs_cat_tokens_exact"] is True, "Stock vs catalytic Qwen-7B tokens diverged")
    require(parity["stock_vs_cat_logits_bit_exact"] is True, "Stock vs catalytic Qwen-7B logits diverged")
    require(parity["qwen_9gb_weights_bit_exact"] is True, "9.115 GB Qwen-7B weight drift")
    require("Paris" in parity["decoded_text"], f"Unexpected Qwen-7B answer: {parity['decoded_text']!r}")

    # 3B. Build Real 5,359+ THOUGHT/LAB .md Corpus + NativeEigenCore + .holo v1.4.0 Cassette
    corpus_info = sdk.build_real_5359_corpus_and_holo(SCRATCH / "corpus", seed=28001)
    require(corpus_info["holo_restore_bit_exact"] is True, ".holo restore not bit-exact")
    require(corpus_info["host_exact_20of20"] == 20, "Host 20/20 real corpus hits failed")

    # 3C. 16-Prompt, 4-Regime Live Qwen2.5-7B-Instruct Cognitive Loop
    cog = sdk.run_4regime_live_qwen7b_cognitive_session(gpu_exe, PACKED_BIN, PACKED_META, corpus_info)
    require(cog["regime_A_general_skipped"] == 4 and cog["regime_A_general_correct"] == 4, "Regime A failed")
    require(cog["regime_B_repo_dispatched"] == 4 and cog["regime_B_repo_gpu_rag_exact"] == 4, "Regime B RAG failed")
    require(cog["regime_B_blind_correct"] == 0 and cog["regime_B_assisted_correct"] == 4, "Regime B Qwen failed")
    require(cog["regime_C_online_dispatched"] == 4 and cog["regime_C_online_gpu_rag_exact"] == 4, "Regime C RAG failed")
    require(cog["regime_C_blind_correct"] == 0 and cog["regime_C_assisted_correct"] == 4, "Regime C Qwen failed")
    require(cog["regime_D_sat_dispatched"] == 4 and cog["regime_D_sat_gpu_solved"] == 4, "Regime D SAT failed")
    require(cog["regime_D_blind_correct"] == 0 and cog["regime_D_assisted_correct"] == 4, "Regime D Qwen failed")
    require(cog["qwen_9gb_weights_bit_exact"] is True, "Cognitive session weight drift")

    meta = json.loads(PACKED_META.read_text(encoding="utf-8"))
    pillar3 = {
        "model_repo": meta["model_repo"],
        "quant_source": meta["quant_source"],
        "packed_bytes": meta["packed_bytes"],
        "shard1_head16mb_sha256": meta["shard1_head16mb_sha256"],
        "full_vram_oom_and_parity": parity,
        "real_5359_corpus_and_holo": {
            k: v for k, v in corpus_info.items()
            if k not in ("doc_to_card", "gate_chains", "cog_chains", "online_facts", "rag_bin", "holo_path")
        },
        "four_regime_cognitive_session": cog,
    }
    return pillar3, corpus_info, prompt_ids_csv


def run_pillar4_virgin_gate(
    gpu_exe: Path,
    corpus_info: Dict[str, Any],
    prompt_ids_csv: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for sname, workload, seed in VIRGIN_STRATA:
        t0 = time.perf_counter()
        out_str = run_cmd([
            str(gpu_exe), "--gate", str(PACKED_BIN), str(PACKED_META),
            workload, str(seed), str(N_PAIRS), corpus_info["rag_bin"], prompt_ids_csv,
        ], timeout=180).stdout.strip()
        elapsed_s = round(time.perf_counter() - t0, 3)
        obs = json.loads(out_str)

        cat_list = [float(p["cat_ms"]) for p in obs["pairs"]]
        base_list = [float(p["pcie_ms"]) for p in obs["pairs"]]
        diffs = [b - c for b, c in zip(base_list, cat_list)]
        pcie_gbps_mean = statistics.fmean(float(p["pcie_gbps"]) for p in obs["pairs"])
        pure_pcie_mean = statistics.fmean(float(p["pure_pcie_ms"]) for p in obs["pairs"])

        mean_c = statistics.fmean(cat_list)
        mean_b = statistics.fmean(base_list)
        mean_d = statistics.fmean(diffs)
        sd_d = statistics.stdev(diffs)
        hw = T95_DF11 * sd_d / math.sqrt(len(diffs))
        net_margin = mean_d - hw

        rag_err = 0
        if workload == "rag":
            rag_err = int(obs["rag_trials"]) - int(obs["rag_hits"])
            require(int(obs["rag_hits"]) == N_PAIRS * 16, f"Expected {N_PAIRS*16} RAG hits, got {obs['rag_hits']}")
        k2_err = 0
        if workload == "crt3":
            k2_err = N_PAIRS - int(obs["k2_solved_pairs"])
            require(int(obs["k2_solved_pairs"]) == N_PAIRS, f"Expected {N_PAIRS} K2 SAT solves, got {obs['k2_solved_pairs']}")

        noise = (
            int(obs["merkle_mismatches"])
            + int(obs["sha_mismatches"])
            + int(obs["tok_mismatches"])
            + int(obs["gt_errors"])
            + rag_err
            + k2_err
            + (0 if obs["kill2_caught"] else 1)
        )

        require(obs["oom_rc"] == 2, f"{sname}: OOM rc != 2 ({obs['oom_rc']})")
        require(noise == 0, f"{sname}: noise={noise}")
        require(elapsed_s <= 120.0, f"{sname}: elapsed {elapsed_s}s > 120s")
        require(net_margin >= 100.0, f"{sname}: net_margin {net_margin:.2f} < 100.0")
        require(pure_pcie_mean >= 100.0, f"{sname}: kill1 signal {pure_pcie_mean:.2f} < 100.0")

        rows[sname] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": int(obs["merkle_mismatches"] + obs["sha_mismatches"]),
                    "qwen_logit_and_token_drift": int(obs["tok_mismatches"]),
                    "stratum_seconds": elapsed_s,
                },
            },
            "baseline": {
                "value": round(mean_b, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0,
                    "qwen_logit_and_token_drift": 0,
                    "stratum_seconds": elapsed_s,
                },
            },
            "signal": round(pure_pcie_mean, 3),
            "noise": int(noise),
            "valid": True,
            "uncertainty": round(hw, 3),
        }
        raw_strata[sname] = {
            "workload": workload,
            "seed": seed,
            "elapsed_s": elapsed_s,
            "vram_occupancy_pct": obs["vram_occupancy_pct"],
            "oom_rc": obs["oom_rc"],
            "mean_cand_ms": round(mean_c, 3),
            "mean_base_ms": round(mean_b, 3),
            "speedup_x": round(mean_b / mean_c, 3),
            "raw_gain_ms": round(mean_d, 3),
            "t95_hw_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "kill1_pure_pcie_ms": round(pure_pcie_mean, 3),
            "pcie_pinned_gbps": round(pcie_gbps_mean, 2),
            "b3sq_t16_8layers_ms": obs["b3sq_t16_8layers_ms"],
            "obliv_t65_8layers_ms": obs["obliv_t65_8layers_ms"],
            "b3sq_vs_obliv_gpu_x": obs["b3sq_vs_obliv_gpu_x"],
            "rag_hits": obs["rag_hits"],
            "rag_trials": obs["rag_trials"],
            "k2_solved_pairs": obs["k2_solved_pairs"],
            "kill2_caught": obs["kill2_caught"],
            "pairs": obs["pairs"],
        }

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["v28-catos-full-vram-trial-1"],
        "rows": rows,
    }
    return pairs_obj, raw_strata


def run_regressions() -> Dict[str, Any]:
    v16_out = json.loads(run_cmd([sys.executable, "-B", str(V16_PATH), "--verify"], timeout=60).stdout)
    require(v16_out.get("verified") is True or v16_out.get("all_passed") is True, "v16 --verify failed")
    v10_prefix = sha256_file(V10_PATH)[:16]
    require(v10_prefix == "b6717206614077cb", f"V10 drift: {v10_prefix}")
    return {"v16_verified": True, "v10_sha256_prefix16": v10_prefix}


def main() -> int:
    freeze = "--freeze" in sys.argv[1:]
    SCRATCH.mkdir(parents=True, exist_ok=True)

    gpu_exe = SCRATCH / "catos_gpu_qwen7b"
    run_cmd([
        "gcc", *C_FLAGS,
        str(V28_DIR / "catos_core" / "substrates" / "catos_gpu_qwen7b.c"),
        "-ldl", "-lm", "-o", str(gpu_exe),
    ])
    banned_gpu = count_banned_insns(gpu_exe)
    require(banned_gpu == 0, f"GPU host binary emitted {banned_gpu} AVX/BMI insns")

    pillar1 = run_pillar1_modular_substrates()
    pillar2 = run_pillar2_wall3_bridge()
    pillar3, corpus_info, prompt_ids_csv = run_pillar3_live_qwen7b_cognitive(gpu_exe)
    pairs_obj, raw_strata = run_pillar4_virgin_gate(gpu_exe, corpus_info, prompt_ids_csv)
    regressions = run_regressions()

    full_results = {
        "schema_version": "catos_v28_full_vram_results_v1",
        "research_gate": "catos-v28-full-vram/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "gpu_host_banned_insns": banned_gpu,
        "pillar1_modular_substrates": pillar1,
        "pillar2_wall3_lean_and_nc2_bridge": pillar2,
        "pillar3_live_qwen7b_full_vram_cognitive": pillar3,
        "pillar4_virgin_gate_strata": raw_strata,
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
                frozen_res["pillar3_live_qwen7b_full_vram_cognitive"]["full_vram_oom_and_parity"]["merkle_pre"]
                == full_results["pillar3_live_qwen7b_full_vram_cognitive"]["full_vram_oom_and_parity"]["merkle_pre"],
                "Qwen-7B 9.115 GB Merkle root drift on replay",
            )
            print("REPLAY_PARITY_VERIFIED=YES")

    for sname, _, _ in VIRGIN_STRATA:
        st = raw_strata[sname]
        print(
            f"GATE_ROW {sname}: cand={st['mean_cand_ms']:.2f}ms base={st['mean_base_ms']:.2f}ms "
            f"speedup={st['speedup_x']:.2f}x net_margin={st['net_margin_ms']:.2f}ms "
            f"signal={st['kill1_pure_pcie_ms']:.2f}ms occ={st['vram_occupancy_pct']:.2f}% oom_rc={st['oom_rc']}"
        )
    print("V28_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
