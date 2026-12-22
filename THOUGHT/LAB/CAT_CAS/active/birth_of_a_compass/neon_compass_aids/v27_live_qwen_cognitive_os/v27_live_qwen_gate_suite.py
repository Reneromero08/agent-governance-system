#!/usr/bin/env python3
"""Grand Unification V27 Harness & Preregistered Gate `live-qwen-cat-os/001` Runner.

Unites Tracks 1 & 2 into ONE live system on real pre-trained Qwen/Qwen2.5-1.5B-Instruct (3.09 GB BF16):
  1. Pillar 1: Hardened Zero-AVX OS Runtime (`catmemd_v2.c`, `libcatmem_os_v2.c`, `v27_os_security_audit.c`)
     closing all 6 Neon Wave 51A security/robustness catches + Wave 51B IEEE-754 BF16 H_3 parity.
  2. Pillar 2: Real Qwen2.5-1.5B-Instruct HuggingFace CPU vs sm_86 PTX GPU parity + Live 12-Prompt
     Compass Epistemic Gating + NativeEigenCore + .holo rank-16 SVD Cognitive Session (4/4 confident
     general prompts skipped & right; 8/8 unseen private-repo 2-hop questions dispatched, 8/8 on-GPU
     CSR RAG exact, 8/8 assisted Qwen exact real card IDs vs 0/8 blind Qwen).
  3. Pillar 3: Preregistered `live-qwen-cat-os/001` RTX 3060 Gate (36 virgin pairs across 3 strata on
     live 3.09 GB Qwen/Qwen2.5-1.5B-Instruct BF16 weights, 0 AVX/AVX2/BMI1/BMI2 host insns).
  4. Pillar 4: Frozen Regressions (`v16.py --verify == true`, V10 SHA-256 prefix `b6717206614077cb`).

Default execution is scratch-only replay (NEVER overwrites frozen JSONs unless `--freeze`).
All invariants use explicit fail-closed `require()` so they remain active under `python -B -O -W error`.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

V27_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = V27_DIR.parents[6]
LAB_ROOT = REPO_ROOT / "THOUGHT" / "LAB"
PLAN_PATH = LAB_ROOT / "_research" / "gates" / "live-qwen-cat-os" / "001.plan.json"
PAIRS_PATH = V27_DIR / "live_qwen_cat_os_pairs.json"
RESULTS_PATH = V27_DIR / "v27_live_qwen_cat_os_results.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_run"
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v27_qwen_model"
PACKED_PATH = MODEL_DIR / "qwen15b_packed.bin"

BRIDGE = V27_DIR.parent / "knowability_bridge"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V16_PATH = BRIDGE / "v16" / "v16.py"

VIRGIN_STRATA: List[Tuple[str, str, int]] = [
    ("virgin_qwen15b_h3_bf16_s270101",      "h3",   270101),
    ("virgin_qwen15b_holo_csr_rag_s270102", "rag",  270102),
    ("virgin_qwen15b_crt3_s5_s270103",      "crt3", 270103),
]
N_PAIRS = 12
GATE_GEN_TOKS = 8
T_CRIT_95_DF11 = 2.201
BANNED_ISA_RE = re.compile(
    r"\b(v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt)\b"
)
C_FLAGS = [
    "-O3", "-std=c11", "-march=x86-64",
    "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
    "-Wall", "-Wextra", "-Werror",
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"V27 INVARIANT FAILED: {msg}")


def run_cmd(cmd: List[str], *, check: bool = True, timeout: int = 180) -> subprocess.CompletedProcess[str]:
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


def count_banned_insns(exe_path: pathlib.Path) -> int:
    dis = run_cmd(["objdump", "-d", str(exe_path)]).stdout
    return sum(1 for ln in dis.splitlines() if BANNED_ISA_RE.search(ln))


def run_pillar1_hardened_os_v2() -> Dict[str, Any]:
    exe_d = SCRATCH / "catmemd_v2"
    lib_os = SCRATCH / "libcatmem_os_v2.so"
    exe_a = SCRATCH / "v27_os_security_audit"

    run_cmd(["gcc", *C_FLAGS, str(V27_DIR / "catmemd_v2.c"), "-o", str(exe_d), "-lm"])
    run_cmd(["gcc", *C_FLAGS, "-fPIC", "-shared", str(V27_DIR / "libcatmem_os_v2.c"), "-o", str(lib_os), "-ldl", "-lpthread"])
    run_cmd(["gcc", *C_FLAGS, str(V27_DIR / "v27_os_security_audit.c"), f"-L{SCRATCH}", "-lcatmem_os_v2", "-Wl,-rpath,$ORIGIN", "-o", str(exe_a), "-lm"])

    b_d = count_banned_insns(exe_d)
    b_l = count_banned_insns(lib_os)
    b_a = count_banned_insns(exe_a)
    require(b_d == 0 and b_l == 0 and b_a == 0, f"AVX/BMI insns found: d={b_d}, l={b_l}, a={b_a}")

    rel_scr = str(SCRATCH.relative_to(REPO_ROOT))
    rel_sock = f"{rel_scr}/d27_suite.sock"
    sock_abs = REPO_ROOT / rel_sock
    if sock_abs.exists():
        sock_abs.unlink()

    dproc = subprocess.Popen(
        [str(exe_d), rel_scr, rel_sock],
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
        require(ready, "catmemd_v2 socket did not become ready")
        audit = json.loads(run_cmd([str(exe_a), rel_sock], timeout=60).stdout.strip())
        require(audit.get("all_passed") is True, f"V27 OS security audit failed: {audit}")
    finally:
        dproc.send_signal(signal.SIGTERM)
        try:
            dproc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            dproc.kill()
            dproc.wait()
        if dproc.stdout is not None:
            dproc.stdout.close()
        if dproc.stderr is not None:
            dproc.stderr.close()

    return {
        "compile_flags": " ".join(C_FLAGS),
        "banned_insns_catmemd_v2": b_d,
        "banned_insns_libcatmem_os_v2": b_l,
        "banned_insns_audit": b_a,
        "security_and_bf16_audit": audit,
    }


def run_pillar2_qwen_parity_and_cognitive(gpu_exe: pathlib.Path) -> Tuple[Dict[str, Any], pathlib.Path, str]:
    sys.path.insert(0, str(V27_DIR))
    import v27_pack_qwen15b as packer  # type: ignore
    import v27_cognitive_controller as cog  # type: ignore

    pack_info = packer.pack_weights()
    hf_ref = pack_info["hf_reference"]
    ids_csv = ",".join(str(x) for x in hf_ref["prompt_ids"])

    # Verify hand-crafted sm_86 PTX Qwen2.5-1.5B-Instruct matches stock HuggingFace top-5 token rank order
    # AND has 100% bit-exact logits/tokens between stock GPU Qwen and catalytic-borrowed GPU Qwen!
    par = json.loads(
        run_cmd([str(gpu_exe), "--parity", str(PACKED_PATH), ids_csv, "4"], timeout=120).stdout.strip()
    )
    require(par["first_top5_ids"] == hf_ref["steps"][0]["top5_ids"], f"HF top-5 mismatch: {par} vs {hf_ref['steps'][0]}")
    require(par["generated_ids"][:3] == hf_ref["generated_ids"][:3], f"HF prefix token mismatch: {par}")
    require(par["stock_vs_cat_tokens_exact"] is True, "stock vs catalytic Qwen tokens diverged")
    require(par["stock_vs_cat_logits_bit_exact"] is True, "stock vs catalytic Qwen logits diverged")
    require(par["qwen_3gb_weights_bit_exact"] is True, "3.09 GB Qwen weights drifted in parity check")

    # Live 12-prompt Compass + NativeEigenCore + .holo rank-16 SVD cognitive session on real Qwen2.5-1.5B!
    brain_info = cog.build_holo_svd_and_eigen_queries(SCRATCH)
    require(brain_info["holo_restore_bit_exact"] is True, "holo cassette reload not bit-exact")
    require(
        brain_info["eigen_virgin_acc"] > brain_info["eigen_cold_acc"]
        and brain_info["eigen_virgin_acc"] > brain_info["eigen_shuffled_acc"],
        f"NativeEigenCore did not beat cold/shuffled controls: {brain_info}",
    )

    session = cog.run_live_qwen_cognitive_session(gpu_exe, SCRATCH, brain_info)
    require(session["general_compass_skipped"] == 4 and session["general_qwen_correct"] == 4, f"Regime A failed: {session}")
    require(
        session["private_repo_compass_dispatched"] == 8
        and session["private_repo_gpu_rag_exact"] == 8
        and session["private_repo_blind_qwen_correct"] == 0
        and session["private_repo_catalytic_assisted_qwen_correct"] == 8
        and session["qwen_3gb_weights_bit_exact"] is True,
        f"Regime B cognitive loop failed: {session}",
    )

    virgin_q_path = pathlib.Path(brain_info["virgin_queries_txt"])
    return (
        {
            "model_repo": "Qwen/Qwen2.5-1.5B-Instruct",
            "packed_bytes": pack_info["packed_bytes"],
            "safetensors_head16mb_sha256": pack_info["safetensors_head16mb_sha256"],
            "hf_cpu_vs_gpu_ptx_parity": {
                "hf_step0_top5_ids": hf_ref["steps"][0]["top5_ids"],
                "gpu_step0_top5_ids": par["first_top5_ids"],
                "hf_step0_top5_logits": hf_ref["steps"][0]["top5_logits"],
                "gpu_step0_top5_logits": par["first_top5_logits"],
                "top5_rank_order_exact": True,
                "stock_vs_cat_tokens_exact": par["stock_vs_cat_tokens_exact"],
                "stock_vs_cat_logits_bit_exact": par["stock_vs_cat_logits_bit_exact"],
                "qwen_3gb_weights_bit_exact": par["qwen_3gb_weights_bit_exact"],
                "ms_per_tok": par["ms_per_tok"],
            },
            "holo_eigen_brain": {k: v for k, v in brain_info.items() if k != "virgin_rows"},
            "live_qwen_cognitive_session": session,
        },
        virgin_q_path,
        ids_csv,
    )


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


def run_pillar3_live_qwen_gate(
    gpu_exe: pathlib.Path, virgin_q_txt: pathlib.Path, prompt_ids_csv: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    plan_sha = sha256_file(PLAN_PATH)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    for stratum_name, workload, seed in VIRGIN_STRATA:
        t0 = time.monotonic()
        proc = run_cmd(
            [
                str(gpu_exe), "--gate", str(PACKED_PATH), workload,
                str(seed), str(N_PAIRS), str(virgin_q_txt), prompt_ids_csv,
            ],
            timeout=180,
        )
        elapsed_s = round(time.monotonic() - t0, 3)
        obs = json.loads(proc.stdout)

        mean_b, mean_c, mean_d, hw = paired_stats(obs["base_ms"], obs["cand_ms"])
        net_margin = mean_d - hw

        noise = (
            int(obs["vram_mismatches"])
            + int(obs["spot_mismatches"])
            + int(obs["logit_mismatches"])
            + int(obs["token_mismatches"])
            + int(obs["gt_errors"])
            + (0 if obs["kill2_omit_uncompute_caught"] else 1)
        )
        if workload == "rag":
            require(obs["rag_hits_cand"] == N_PAIRS * GATE_GEN_TOKS, f"cand RAG hits {obs['rag_hits_cand']} != {N_PAIRS*GATE_GEN_TOKS}")
            require(obs["rag_hits_base"] == N_PAIRS * GATE_GEN_TOKS, f"base RAG hits {obs['rag_hits_base']} != {N_PAIRS*GATE_GEN_TOKS}")

        valid = (
            noise == 0
            and int(obs["extra_vram_allocs"]) == 0
            and elapsed_s <= 90.0
            and obs["kill2_omit_uncompute_caught"] is True
        )
        require(valid, f"stratum {stratum_name} failed validity (noise={noise}, elapsed={elapsed_s})")
        require(net_margin >= 60.0, f"stratum {stratum_name} net margin {net_margin:.2f} < 60.0")
        require(float(obs["kill1_signal_ms"]) >= 60.0, f"stratum {stratum_name} signal < 60.0")

        rows[stratum_name] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": int(obs["extra_vram_allocs"]),
                    "net_dirty_bits": int(obs["vram_mismatches"] + obs["spot_mismatches"]),
                    "qwen_logit_and_token_drift": int(obs["logit_mismatches"] + obs["token_mismatches"]),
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
        "trials": ["v27-live-qwen-cat-os-trial-1"],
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

    gpu_exe = SCRATCH / "v27_qwen_catalytic_gpu"
    run_cmd(["gcc", *C_FLAGS, str(V27_DIR / "v27_qwen_catalytic_gpu.c"), "-ldl", "-lm", "-o", str(gpu_exe)])
    banned_gpu = count_banned_insns(gpu_exe)
    require(banned_gpu == 0, f"GPU host binary emitted {banned_gpu} AVX/BMI insns")

    pillar1 = run_pillar1_hardened_os_v2()
    pillar2, virgin_q_txt, prompt_ids_csv = run_pillar2_qwen_parity_and_cognitive(gpu_exe)
    pairs_obj, raw_strata = run_pillar3_live_qwen_gate(gpu_exe, virgin_q_txt, prompt_ids_csv)
    regressions = run_regressions()

    full_results = {
        "schema_version": "v27_live_qwen_cat_os_results_v1",
        "research_gate": "live-qwen-cat-os/001",
        "branch_status": "OPEN",
        "plan_sha256": pairs_obj["plan_sha256"],
        "gpu_host_banned_insns": banned_gpu,
        "pillar1_hardened_os_v2": pillar1,
        "pillar2_live_qwen_cognitive_loop": pillar2,
        "pillar3_live_qwen15b_gpu_gate_strata": raw_strata,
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
                frozen_res["pillar2_live_qwen_cognitive_loop"]["holo_eigen_brain"]["holo_cassette_sha256"]
                == full_results["pillar2_live_qwen_cognitive_loop"]["holo_eigen_brain"]["holo_cassette_sha256"],
                "holo_cassette_sha256 drift on replay",
            )
            for sname, _, _ in VIRGIN_STRATA:
                require(
                    frozen_res["pillar3_live_qwen15b_gpu_gate_strata"][sname]["obs"]["base_merkle_sha256"]
                    == full_results["pillar3_live_qwen15b_gpu_gate_strata"][sname]["obs"]["base_merkle_sha256"],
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
    print("V27_ALL_INVARIANTS_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
