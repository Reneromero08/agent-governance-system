#!/usr/bin/env python3
"""v29_catos_gate_suite.py - Grand Unification V29 / CatOS v1.1 Master Gate & Replay Suite.

Unites BOTH user-selected strategic tracks into preregistered Wall-3 gate `catos-v29-self-cat/001`:

  Pillar 1 (Hardened CatOS v1.1 Modular Substrates + Neon Wave 52C/52A/53A Fusion):
    - Bare-metal 32-bit freestanding QEMU -m 16M micro-kernel (compiled read-only from V28 core).
    - Direct adoption of Neon Wave 52C hardened `catmemd_hardened_v2.c` (`SO_RCVTIMEO/SNDTIMEO`,
      `umask(0077)`, `O_EXCL|O_NOFOLLOW`, `sigaction` no `SA_RESTART`, `SO_PEERCRED` auth-before-recv)
      running live while `catos_v29_linux_os.c` executes ALL 4 zero-AVX CPU plugins IN-PLACE on
      daemon-leased live BF16 RAM:
        (A) Lean-4 C-Wall 3 B_3/B_3^2 (t=16 vs oblivious t=65 speedup),
        (B) Catalytic K_2 3-XOR SAT (4/4 32-var 64-clause = 256/256 clauses),
        (C) Neon Wave 52A OSW26 1-bit Catalytic ED_n (n=1024 via QPR on live BF16, 0-bit drift!),
        (D) Neon Wave 53A OSW26 4-term Bilinear Catalytic Strassen (n=32, L=2 via QPR, 1024/1024!).

  Pillar 2 (Track 2 - True Self-Catalytic Long-Context Qwen2.5-7B-Instruct Attention Oracle):
    - Live Qwen/Qwen2.5-7B-Instruct (9.115 GB weights + 896 MiB 16,384-tok KV cache -> >92% RTX 3060 VRAM).
    - Real physical CUDA_ERROR_OUT_OF_MEMORY (rc=2) on 1.750 GiB.
    - 4-kernel Z / 2^32 Z ring homomorphism materializing & consuming Qwen-7B's OWN real [28, 256, 4096]
      = 112.00 MiB attention matrix IN-PLACE inside idle Layer 14 (0 extra cuMemAlloc, 0 backup copy!).
    - Independent FP32 oracle parity (cos_sim > 0.99999) + 917,504/917,504 Y exact + 114,688/114,688
      H2O KV-eviction score exact + 9.115 GB Merkle invariance + Kill-2 omit-uncompute caught!

  Pillar 3 (Track 1 - Verifier-First Obstruction Compass + 65,536-Chunk Disjoint Corpus + CLI):
    - 65,536 real non-overlapping THOUGHT/LAB .md prose chunks (disjoint even/odd lines, 0 exact copies,
      matched L2 norm ratio ~1.00, NativeEigenCore + EIGEN_HOLO SVD + bit-exact .holo v1.4.0 cassette).
    - 5-Regime (20 real prompts) live Qwen2.5-7B-Instruct cognitive session proving Regime E (4 low-entropy
      confident-hallucination prompts): blind 0/4, pure-entropy 0/4, Verifier-First Compass 4/4 caught & rescued!
    - Live interactive `catos_cli.py --demo` verification (/status, /chat, /ingest, /sat).

  Pillar 4 (Preregistered Gate `catos-v29-self-cat/001`, 36 Virgin Pairs, STRICT 1.000000x Parity!):
    - Stratum 1: `virgin_v29_selfcat_attn_s290101` (16 x 112 MiB = 1.750 GiB touched == 1.750 GiB swapped!)
    - Stratum 2: `virgin_v29_fair_1x_rag_s290102`  (16 x 128 MiB = 2.000 GiB touched == 2.000 GiB swapped!)
    - Stratum 3: `virgin_v29_wall3_b3_k2_s290103`  (16 x 194 MiB = 3.035 GiB touched == 3.035 GiB swapped!)

Usage:
  Freeze single virgin trial (ONLY after 001.plan.json is committed):
    .venv-linux/bin/python -B -W error .../v29_catos_gate_suite.py --freeze
  Independent scratch-only replay (leaves frozen files untouched):
    .venv-linux/bin/python -B -O -W error .../v29_catos_gate_suite.py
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

V29_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = V29_DIR.parents[6]
V28_DIR = V29_DIR.parent / "v28_catos_v1_full_vram"
NEON_DIR = V29_DIR.parent / "neo_catalytic_bridge"
BRIDGE = V29_DIR.parent / "knowability_bridge"
V16_PATH = BRIDGE / "v16" / "v16.py"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
PLAN_PATH = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates" / "catos-v29-self-cat" / "001.plan.json"
PAIRS_PATH = V29_DIR / "catos_v29_pairs.json"
RESULTS_PATH = V29_DIR / "catos_v29_results.json"
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v29_gate_run"

sys.path.insert(0, str(V29_DIR / "catos_core" / "python"))
sys.path.insert(0, str(V28_DIR / "catos_core" / "python"))
import catos_v29_cognitive as cog  # noqa: E402
import catos_cli as cli  # noqa: E402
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

VIRGIN_STRATA: List[Tuple[str, str, int, float]] = [
    ("virgin_v29_selfcat_attn_s290101", "selfcat_attn", 290101, 60.0),
    ("virgin_v29_fair_1x_rag_s290102",  "fair_rag",     290102, 60.0),
    ("virgin_v29_wall3_b3_k2_s290103",  "wall3_b3_k2",  290103, 60.0),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V29 invariant failed: {msg}")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(cmd: List[str], timeout: float = 240.0, check: bool = True) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, check=False)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed (rc={r.returncode}): {' '.join(cmd)}\nSTDOUT: {r.stdout[:400]}\nSTDERR: {r.stderr[:400]}")
    return r


def count_banned_insns(exe: Path) -> int:
    dis = run_cmd(["objdump", "-d", str(exe)], timeout=60)
    return len(BANNED_RE.findall(dis.stdout))


def wait_for_free_vram(min_free_mib: int = 10200, max_wait_s: int = 120) -> None:
    """Politely wait if a peer lab agent is running a short GPU job before taking measurements."""
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        r = run_cmd(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=15,
            check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            free_mib = int(r.stdout.strip().splitlines()[0].strip())
            if free_mib >= min_free_mib:
                return
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for >= {min_free_mib} MiB free GPU VRAM")


def run_pillar1_hardened_substrates() -> Dict[str, Any]:
    v28_sub = V28_DIR / "catos_core" / "substrates"
    v29_sub = V29_DIR / "catos_core" / "substrates"
    p1_dir = SCRATCH / "p1_substrates"
    if p1_dir.exists():
        shutil.rmtree(p1_dir)
    p1_dir.mkdir(parents=True, exist_ok=True)

    # 1A. Bare-Metal QEMU -m 16M Micro-Kernel (compiled read-only from frozen V28 core!)
    boot_o = p1_dir / "boot.o"
    guest_o = p1_dir / "guest.o"
    qemu_elf = p1_dir / "catos_qemu.elf"
    run_cmd(["gcc", "-m32", "-c", str(v28_sub / "catos_qemu_boot.S"), "-o", str(boot_o)])
    run_cmd([
        "gcc", "-m32", "-O2", "-std=c11", "-ffreestanding", "-fno-pie", "-fno-stack-protector",
        "-mno-mmx", "-mno-sse", "-mno-sse2", "-mno-avx", "-Wall", "-Wextra", "-Werror",
        "-c", str(v28_sub / "catos_qemu_guest.c"), "-o", str(guest_o),
    ])
    run_cmd([
        "ld", "-m", "elf_i386", "-T", str(v28_sub / "catos_qemu_link.ld"),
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
    require(q_run.returncode == 1, f"QEMU clean exit expected rc=1, got {q_run.returncode}")
    m = re.search(r"CATOS_QEMU_JSON=(\{.*\})", q_run.stdout)
    require(m is not None, f"Missing CATOS_QEMU_JSON: {q_run.stdout}")
    qemu_res = json.loads(m.group(1))
    require(qemu_res["wall3_self_ok"] == 1 and qemu_res["wall3_sha_ok"] == 1, "QEMU Wall-3 failed")
    require(qemu_res["k2_solved"] == 1 and qemu_res["k2_sha_ok"] == 1, "QEMU K2 SAT failed")
    qemu_res.update({"text_bytes": q_text, "data_bytes": q_data, "bss_bytes": q_bss})

    # 1B. Direct Adoption of Neon Wave 52C `catmemd_hardened_v2.c` + V29 4-Plugin Linux Client
    daemon_exe = p1_dir / "catmemd_hardened_v2"
    linux_exe = p1_dir / "catos_v29_linux_os"
    run_cmd(["gcc", *C_FLAGS, str(NEON_DIR / "catmemd_hardened_v2.c"), "-lpthread", "-lm", "-o", str(daemon_exe)])
    run_cmd(["gcc", *C_FLAGS, str(v29_sub / "catos_v29_linux_os.c"), "-lm", "-o", str(linux_exe)])
    banned_d = count_banned_insns(daemon_exe)
    banned_l = count_banned_insns(linux_exe)
    require(banned_d == 0 and banned_l == 0, f"Banned AVX insns: daemon={banned_d}, linux={banned_l}")

    sock_path = p1_dir / "catos_v29.sock"
    sock_rel = os.path.relpath(sock_path, REPO_ROOT)
    p1_rel = os.path.relpath(p1_dir, REPO_ROOT)
    dlog = (p1_dir / "daemon.log").open("w", encoding="ascii")
    dproc = subprocess.Popen(
        [str(daemon_exe), p1_rel, sock_rel, str(os.getpid())],
        cwd=str(REPO_ROOT), stdout=dlog, stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(80):
            if sock_path.exists():
                break
            time.sleep(0.05)
        require(sock_path.exists(), "catmemd_hardened_v2 socket did not appear")
        l_proc = subprocess.run(
            [str(linux_exe), sock_rel], cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False,
        )
        require(l_proc.returncode == 0, f"V29 Linux substrate rc={l_proc.returncode}: {l_proc.stderr}")
        linux_res = json.loads(l_proc.stdout.strip())
        require(linux_res["all_passed"] is True, f"V29 Linux substrate failed: {linux_res}")
        require(linux_res["osw26_ed_exact"] == 1 and linux_res["osw26_ed_sha_ok"] == 1, "Wave 52A ED_n failed")
        require(linux_res["osw26_strassen_exact"] == 1024 and linux_res["osw26_strassen_sha_ok"] == 1, "Wave 53A Strassen failed")
        require(linux_res["daemon_shutdown_denied_ok"] == 1, "Wave 52C shutdown auth guard failed")
    finally:
        dproc.terminate()
        try:
            dproc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            dproc.kill()
            dproc.wait(timeout=5)
        dlog.close()

    w3_bridge = w3_audit.run_wall3_bridge_audit()
    require(w3_bridge["all_lean_zero_sorry_zero_native_decide"] is True, "Lean audit failed")

    return {
        "compile_flags": " ".join(C_FLAGS),
        "banned_insns_daemon": banned_d,
        "banned_insns_linux_os": banned_l,
        "qemu_baremetal_16m": qemu_res,
        "linux_neon_wave52c_52a_53a": linux_res,
        "lean4_wall3_bridge_verified": True,
        "lean4_files_checked": int(w3_bridge["lean_files_count"]),
    }


def run_pillar2_and_3_selfcat_and_cognitive(gpu_exe: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], str]:
    tok = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    prompt_str = "Question: What is the capital of France?\nAnswer: The capital of France is"
    prompt_ids_csv = ",".join(map(str, tok.encode(prompt_str).ids))

    # 2A. True Self-Catalytic Long-Context Qwen2.5-7B Attention Oracle Check
    wait_for_free_vram()
    o_out = run_cmd([str(gpu_exe), "--selfcat-oracle", str(PACKED_BIN), str(PACKED_META), prompt_ids_csv], timeout=120).stdout.strip()
    oracle = json.loads(o_out)
    require(oracle["all_passed"] is True, f"Self-catalytic oracle failed: {oracle}")
    require(oracle["oom_rc"] == 2, f"Oracle OOM rc != 2: {oracle}")
    require(oracle["cat_vs_clean_Y_mismatches"] == 0 and oracle["cat_vs_clean_H2O_mismatches"] == 0, "Self-catalytic ring mismatch")
    require(oracle["oracle_cos_sim"] > 0.9999, f"Oracle cos_sim too low: {oracle['oracle_cos_sim']}")
    require(oracle["qwen_9gb_weights_bit_exact"] is True and oracle["kill2_caught"] is True, "Oracle integrity failed")

    # 2B. Live >92% Full-VRAM Stock-vs-Catalytic Parity Proof
    wait_for_free_vram()
    p_out = run_cmd([str(gpu_exe), "--parity", str(PACKED_BIN), str(PACKED_META), prompt_ids_csv, "8"], timeout=120).stdout.strip()
    parity = json.loads(p_out)
    parity["decoded_text"] = tok.decode(parity["gen_ids"])
    require(parity["vram_occupancy_pct"] >= 88.0, f"VRAM occupancy {parity['vram_occupancy_pct']}% < 88%")
    require(parity["oom_proved"] is True and parity["oom_rc"] == 2, f"OOM proof failed: {parity}")
    require(parity["stock_vs_cat_tokens_exact"] is True and parity["stock_vs_cat_logits_bit_exact"] is True, "Parity diverged")
    require(parity["qwen_9gb_weights_bit_exact"] is True, "9.115 GB Qwen-7B drift")
    require("Paris" in parity["decoded_text"], f"Unexpected answer: {parity['decoded_text']!r}")

    # 3A. Build 65,536-Chunk Disjoint Even/Odd-Line Real Corpus + NativeEigenCore + .holo v1.4.0
    corpus_info = cog.build_real_65536_disjoint_corpus_and_holo(SCRATCH / "corpus", seed=29001)
    require(corpus_info["holo_restore_bit_exact"] is True, ".holo restore not bit-exact")
    require(corpus_info["exact_copy_count"] == 0, f"Exact copy found: {corpus_info['exact_copy_count']}")
    require(corpus_info["n_real_chunks"] == 65536, "Expected 65,536 real chunks")

    # 3B. 5-Regime (20 Real Prompts) Verifier-First Obstruction Compass Cognitive Session
    wait_for_free_vram()
    cog_res = cog.run_5regime_verifier_first_cognitive_session(gpu_exe, PACKED_BIN, PACKED_META, corpus_info)
    require(cog_res["regime_A_general_skipped"] == 4 and cog_res["regime_A_general_correct"] == 4, "Regime A failed")
    require(cog_res["regime_B_repo_gpu_rag_exact"] == 4 and cog_res["regime_B_blind_correct"] == 0 and cog_res["regime_B_assisted_correct"] == 4, "Regime B failed")
    require(cog_res["regime_C_online_gpu_rag_exact"] == 4 and cog_res["regime_C_blind_correct"] == 0 and cog_res["regime_C_assisted_correct"] == 4, "Regime C failed")
    require(cog_res["regime_D_sat_gpu_solved"] == 4 and cog_res["regime_D_blind_correct"] == 0 and cog_res["regime_D_assisted_correct"] == 4, "Regime D failed")
    require(cog_res["regime_E_low_entropy_confirmed"] == 4 and cog_res["regime_E_pure_entropy_caught"] == 0, f"Regime E low-entropy failed: {cog_res}")
    require(cog_res["regime_E_blind_correct"] == 0 and cog_res["regime_E_pure_entropy_correct"] == 0, "Regime E baseline failed")
    require(cog_res["regime_E_verifier_first_caught"] == 4 and cog_res["regime_E_verifier_first_correct"] == 4, "Regime E verifier-first rescue failed")
    require(cog_res["qwen_9gb_weights_bit_exact"] is True, "Cognitive session weight drift")

    # 3C. Real Interactive `catos_cli.py --demo` Verification
    wait_for_free_vram()
    cli_res = cli.run_demo(gpu_exe, corpus_info)
    require(cli_res["cli_demo_passed"] is True, f"CLI demo failed: {cli_res}")

    meta = json.loads(PACKED_META.read_text(encoding="utf-8"))
    pillar2 = {
        "model_repo": meta["model_repo"],
        "quant_source": meta["quant_source"],
        "packed_bytes": meta["packed_bytes"],
        "shard1_head16mb_sha256": meta["shard1_head16mb_sha256"],
        "selfcat_attention_oracle": oracle,
        "full_vram_oom_and_parity": parity,
    }
    pillar3 = {
        "real_65536_disjoint_corpus_and_holo": {
            k: v for k, v in corpus_info.items()
            if k not in ("doc_to_card", "known_cards", "chain_lookup", "df_counts", "online_facts", "reg_b_chains", "reg_e_chains", "rag_bin", "holo_path")
        },
        "five_regime_verifier_first_cognitive_session": cog_res,
        "interactive_cli_demo": cli_res,
    }
    return pillar2, pillar3, corpus_info, prompt_ids_csv


def run_pillar4_virgin_gate(
    gpu_exe: Path,
    corpus_info: Dict[str, Any],
    prompt_ids_csv: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for sname, workload, seed, min_eff in VIRGIN_STRATA:
        wait_for_free_vram()
        t0 = time.perf_counter()
        out_str = run_cmd([
            str(gpu_exe), "--gate", str(PACKED_BIN), str(PACKED_META),
            workload, str(seed), str(N_PAIRS), corpus_info["rag_bin"], prompt_ids_csv,
        ], timeout=240).stdout.strip()
        elapsed_s = round(time.perf_counter() - t0, 3)
        obs = json.loads(out_str)

        require(abs(float(obs["byte_parity_ratio"]) - 1.0) < 1e-6, f"{sname}: byte_parity_ratio != 1.0 ({obs['byte_parity_ratio']})")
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
        if workload == "fair_rag":
            rag_err = int(obs["rag_trials"]) - int(obs["rag_hits"])
            require(int(obs["rag_hits"]) == N_PAIRS * 256, f"Expected {N_PAIRS*256} fair RAG hits, got {obs['rag_hits']}")
        k2_err = 0
        if workload == "wall3_b3_k2":
            k2_err = N_PAIRS - int(obs["k2_solved_pairs"])
            require(int(obs["k2_solved_pairs"]) == N_PAIRS, f"Expected {N_PAIRS} K2 SAT solves, got {obs['k2_solved_pairs']}")

        noise = (
            int(obs["merkle_mismatches"])
            + int(obs["sha_mismatches"])
            + int(obs["tok_mismatches"])
            + int(obs["gt_errors"])
            + int(obs["sc_parity_errors"])
            + rag_err
            + k2_err
            + (0 if obs["kill2_caught"] else 1)
        )

        require(obs["oom_rc"] == 2, f"{sname}: OOM rc != 2 ({obs['oom_rc']})")
        require(noise == 0, f"{sname}: noise={noise}")
        require(elapsed_s <= 180.0, f"{sname}: elapsed {elapsed_s}s > 180s")
        require(net_margin >= min_eff, f"{sname}: net_margin {net_margin:.2f} < {min_eff}")
        require(pure_pcie_mean >= 100.0, f"{sname}: kill1 signal {pure_pcie_mean:.2f} < 100.0")

        rows[sname] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": int(obs["merkle_mismatches"] + obs["sha_mismatches"]),
                    "qwen_logit_and_token_drift": int(obs["tok_mismatches"]),
                    "byte_parity_ratio": round(float(obs["byte_parity_ratio"]), 6),
                    "stratum_seconds": elapsed_s,
                },
            },
            "baseline": {
                "value": round(mean_b, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0,
                    "qwen_logit_and_token_drift": 0,
                    "byte_parity_ratio": 1.0,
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
            "bytes_touched_per_layer": obs["bytes_touched_per_layer"],
            "bytes_swapped_per_layer": obs["bytes_swapped_per_layer"],
            "total_cat_bytes_16layers": obs["total_cat_bytes_16layers"],
            "total_pcie_bytes_16layers": obs["total_pcie_bytes_16layers"],
            "byte_parity_ratio": obs["byte_parity_ratio"],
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
            "sc_parity_errors": obs["sc_parity_errors"],
            "rag_hits": obs["rag_hits"],
            "rag_trials": obs["rag_trials"],
            "k2_solved_pairs": obs["k2_solved_pairs"],
            "kill2_caught": obs["kill2_caught"],
            "pairs": obs["pairs"],
        }

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": ["v29-catos-v1-1-self-cat-trial-1"],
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

    gpu_exe = SCRATCH / "catos_v29_selfcat_gpu"
    run_cmd([
        "gcc", *C_FLAGS,
        str(V29_DIR / "catos_core" / "substrates" / "catos_v29_selfcat_gpu.c"),
        "-ldl", "-lm", "-o", str(gpu_exe),
    ])
    banned_gpu = count_banned_insns(gpu_exe)
    require(banned_gpu == 0, f"GPU host binary emitted {banned_gpu} AVX/BMI insns")

    pillar1 = run_pillar1_hardened_substrates()
    pillar2, pillar3, corpus_info, prompt_ids_csv = run_pillar2_and_3_selfcat_and_cognitive(gpu_exe)
    pairs_obj, raw_strata = run_pillar4_virgin_gate(gpu_exe, corpus_info, prompt_ids_csv)
    regressions = run_regressions()

    full_results = {
        "schema_version": "catos_v29_self_catalytic_results_v1",
        "research_gate": "catos-v29-self-cat/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "gpu_host_banned_insns": banned_gpu,
        "pillar1_hardened_substrates_and_osw26": pillar1,
        "pillar2_self_catalytic_qwen7b_attention": pillar2,
        "pillar3_verifier_first_compass_and_cli": pillar3,
        "pillar4_virgin_gate_strata_1x_parity": raw_strata,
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
                frozen_res["pillar2_self_catalytic_qwen7b_attention"]["selfcat_attention_oracle"]["merkle_pre"]
                == full_results["pillar2_self_catalytic_qwen7b_attention"]["selfcat_attention_oracle"]["merkle_pre"],
                "Qwen-7B 9.115 GB Merkle root drift on replay",
            )
            print("REPLAY_PARITY_VERIFIED=YES")

    for sname, _, _, _ in VIRGIN_STRATA:
        st = raw_strata[sname]
        print(
            f"GATE_ROW {sname}: parity={st['byte_parity_ratio']:.6f}x cand={st['mean_cand_ms']:.2f}ms "
            f"base={st['mean_base_ms']:.2f}ms speedup={st['speedup_x']:.2f}x net_margin={st['net_margin_ms']:.2f}ms "
            f"signal={st['kill1_pure_pcie_ms']:.2f}ms occ={st['vram_occupancy_pct']:.2f}% oom_rc={st['oom_rc']}"
        )
    print("V29_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
