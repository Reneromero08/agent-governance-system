"""
Wave 55A Working System #1:
  1. Fair Dual-Pinned & 2-Stream Pipelined Async PCIe Audit of V29's Z/2^32Z
     Self-Catalytic Long-Context Qwen2.5-7B Attention (Regime 1 concurrent decode
     AND Regime 2 standalone 1.750 GiB prefill).
  2. First Live All-28-Layer Qwen/Qwen2.5-7B-Instruct Self-Catalytic Causal Attention
     Prefill + Live 28-Layer H2O KV Eviction + Autoregressive Generation Verification.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave55a_v29_async_and_28layer_selfcat.py
HARDWARE DEPENDENCY: optional (RTX 3060 sm_86 via libcuda.so.1; pure stdlib + tokenizers + gcc)
"""

from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

CAT_CAS_ROOT = Path(__file__).resolve().parents[4]
REPO_ROOT = CAT_CAS_ROOT.parents[2]
BRIDGE_DIR = Path(__file__).resolve().parent
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave55a_selfcat_28l"

C_SRC = BRIDGE_DIR / "v29_fair_async_and_28layer_selfcat_qwen7b.c"
OUT_JSON = BRIDGE_DIR / "wave55a_v29_async_and_28layer_selfcat_results.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)
T_CRIT_95_BY_DF = {
    1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263,
    4: 2.7764451051977987, 5: 2.5705818366147395, 6: 2.4469118487916806,
    7: 2.3646242510102993, 8: 2.3060041350333704, 9: 2.2621571627409915,
    10: 2.2281388519649385, 11: 2.200985160082949, 12: 2.1788128296634177,
    15: 2.131449545559323, 19: 2.093024054408263, 23: 2.0686576104190406,
    29: 2.045229642132703,
}


def t_crit_95(df: int) -> float:
    if df in T_CRIT_95_BY_DF:
        return T_CRIT_95_BY_DF[df]
    return 1.959963984540054 if df >= 30 else T_CRIT_95_BY_DF[max(k for k in T_CRIT_95_BY_DF if k < df)]


def check_binary_hygiene(bin_path: Path) -> dict:
    od = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True)
    total_insns = 0
    banned = []
    for line in od.stdout.splitlines():
        if "\t" in line and re.match(r"^\s*[0-9a-f]+:\t", line):
            total_insns += 1
            if BANNED_INSN_RE.search(line):
                banned.append(line.strip())
    nm = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=True)
    shm_syms = [
        ln.strip()
        for ln in nm.stdout.splitlines()
        if any(tok in ln for tok in ("shm_open", "shm_unlink", "shmget", "shmat"))
    ]
    return {"total_insns": total_insns, "banned_avx_bmi_count": len(banned), "shm_syms": shm_syms}


def paired_stats(rows: list[dict], base_key: str) -> dict:
    cats = [float(r["cat_ms"]) for r in rows]
    bases = [float(r[base_key]) for r in rows]
    diffs = [b - c for c, b in zip(cats, bases)]
    ratios = [b / c for c, b in zip(cats, bases) if c > 0.0]
    n = len(rows)
    mean_cat = statistics.fmean(cats)
    mean_base = statistics.fmean(bases)
    mean_diff = statistics.fmean(diffs)
    sd_diff = statistics.stdev(diffs) if n > 1 else 0.0
    se_diff = sd_diff / math.sqrt(n) if n > 1 else 0.0
    t95_hw = t_crit_95(n - 1) * se_diff if n > 1 else 0.0
    return {
        "n_pairs": n,
        "df": max(0, n - 1),
        "mean_cat_ms": round(mean_cat, 3),
        "median_cat_ms": round(statistics.median(cats), 3),
        "mean_base_ms": round(mean_base, 3),
        "median_base_ms": round(statistics.median(bases), 3),
        "ratio_of_means_x": round(mean_base / mean_cat, 4) if mean_cat > 0.0 else 0.0,
        "median_paired_ratio_x": round(statistics.median(ratios), 4) if ratios else 0.0,
        "mean_diff_ms": round(mean_diff, 3),
        "median_diff_ms": round(statistics.median(diffs), 3),
        "sd_diff_ms": round(sd_diff, 3),
        "ci95_halfwidth_ms": round(t95_hw, 3),
        "ci95_low_ms": round(mean_diff - t95_hw, 3),
        "ci95_high_ms": round(mean_diff + t95_hw, 3),
        "cat_wins": sum(1 for d in diffs if d > 0.0),
    }


def main() -> int:
    t_start = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)

    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"
    if not packed_bin.exists() or not meta_json.exists() or not tok_json.exists():
        raise FileNotFoundError(f"Missing cached Qwen2.5-7B files in {MODEL_DIR}")

    bin_path = SCRATCH_DIR / "v29_fair_async_and_28layer_selfcat_qwen7b"
    subprocess.run(
        [
            "gcc", "-O3", "-std=c11", "-march=x86-64",
            "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-Wall", "-Wextra", "-Werror",
            str(C_SRC), "-ldl", "-lm", "-o", str(bin_path),
        ],
        check=True,
    )
    hygiene = check_binary_hygiene(bin_path)
    if hygiene["banned_avx_bmi_count"] != 0 or hygiene["shm_syms"]:
        raise RuntimeError(f"Binary hygiene failed: {hygiene}")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_json))

    # Prompt 1: concise factual prompt for async benchmark burst
    p_short = "Question: What is the capital of France?\nAnswer:"
    p_short_csv = ",".join(str(i) for i in tok.encode(p_short).ids)

    # Prompt 2: rich ~200-token multi-paragraph context + factual extraction question for real all-28-layer prefill + H2O eviction!
    p_28l = (
        "<|im_start|>system\nYou are a precise technical assistant. Answer directly using the dossier.<|im_end|>\n"
        "<|im_start|>user\nOperations Dossier:\n"
        "Facility Orion is located in Reykjavik and manages the geothermal cooling loop.\n"
        "Facility Meridian is located in Zurich and coordinates precision timing relays.\n"
        "Facility Helios is located in Kyoto and operates the optical telemetry gateway.\n"
        "Routine status log batch 1: ambient pressure 101.3 kPa, intake temperature 18.4 C, backup inverter idle, "
        "storage raid healthy across four parity groups, link jitter 0.4 ms, zero packet drops.\n"
        "Routine status log batch 2: thermal sensors nominal, bus voltage steady at 12.0 V, fan speed 1450 rpm, "
        "clock drift under 1.2 ms, checksum batch completed without retries across all nodes.\n"
        "Routine status log batch 3: fiber diagnostics green, queue depth zero, power draw steady at 214 W, "
        "daily audit digest archived to cold storage without warnings.\n"
        "Question: Which city hosts Facility Meridian? Reply with the city name and a brief one-sentence confirmation.<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    p_28l_ids = tok.encode(p_28l).ids
    if len(p_28l_ids) > 256:
        raise RuntimeError(f"28-layer prompt too long: {len(p_28l_ids)}")
    p_28l_csv = ",".join(str(i) for i in p_28l_ids)

    # 1. Run Fair Dual-Pinned + 2-Stream Pipelined Async PCIe Audit of V29 Self-Cat Attention
    r_async = subprocess.run(
        [str(bin_path), "--bench-async", str(packed_bin), str(meta_json), "12", p_short_csv],
        capture_output=True, text=True, check=True,
    )
    bench = json.loads(r_async.stdout.strip())
    bench["regime1_stats"] = paired_stats(bench["regime1_concurrent_decode_pairs"], "pcie_async_ms")
    bench["regime2_stats"] = paired_stats(bench["regime2_standalone_prefill_pipelined_pairs"], "pcie_pipelined_ms")

    # 2. Run REAL All-28-Layer Live Self-Catalytic Qwen2.5-7B Causal Prefill + H2O KV Eviction + 16-Tok Decode
    r_28l = subprocess.run(
        [str(bin_path), "--rollout-28layer", str(packed_bin), str(meta_json), p_28l_csv, "16"],
        capture_output=True, text=True, check=True,
    )
    roll = json.loads(r_28l.stdout.strip())
    roll["stock_decoded"] = tok.decode(roll["stock_gen"])
    roll["selfcat_28l_decoded"] = tok.decode(roll["selfcat_28l_gen"])
    roll["h2o_top50_decoded"] = tok.decode(roll["h2o_top50_gen"])
    roll["h2o_recency50_decoded"] = tok.decode(roll["h2o_recency50_gen"])
    roll["h2o_bot50_decoded"] = tok.decode(roll["h2o_bot50_gen"])
    roll["stock_mentions_zurich"] = "zurich" in roll["stock_decoded"].lower()
    roll["selfcat_28l_mentions_zurich"] = "zurich" in roll["selfcat_28l_decoded"].lower()
    roll["h2o_top50_mentions_zurich"] = "zurich" in roll["h2o_top50_decoded"].lower()
    roll["h2o_recency50_mentions_zurich"] = "zurich" in roll["h2o_recency50_decoded"].lower()
    roll["h2o_bot50_mentions_zurich"] = "zurich" in roll["h2o_bot50_decoded"].lower()

    all_passed = bool(
        hygiene["banned_avx_bmi_count"] == 0
        and len(hygiene["shm_syms"]) == 0
        and bench["oom_proved"] is True
        and bench["merkle_mismatches"] == 0
        and bench["sha_mismatches"] == 0
        and bench["logit_mismatches"] == 0
        and bench["parity_errors"] == 0
        and bench["kill_omit_uncompute_caught"] is True
        and roll["qwen_9gb_weights_bit_exact"] is True
        and roll["kill_omit_uncompute_caught"] is True
        and roll["logit_152k_cos_sim"] > 0.999
        and roll["selfcat_28l_mentions_zurich"] is True
    )

    out = {
        "schema_version": "wave55a_v29_async_and_28layer_selfcat_v1",
        "research_gate": "diagnostic Wave 55A fair async-pipelined PCIe audit of V29 self-catalytic attention and live all-28-layer Qwen2.5-7B self-catalytic causal prefill + H2O KV eviction",
        "all_passed": all_passed,
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "binary_hygiene": hygiene,
        "part1_v29_fair_async_and_pipelined_pcie_audit": bench,
        "part2_live_28layer_selfcat_qwen7b_rollout": roll,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "all_passed": all_passed,
        "elapsed_s": out["elapsed_s"],
        "binary_hygiene": hygiene,
        "part1_async_audit": {
            "vram_occupancy_pct": bench["vram_occupancy_pct"],
            "oom_rc": bench["oom_rc"],
            "oom_chunks_succeeded_of_16": bench["oom_chunks_succeeded_of_16"],
            "stock_llm_8tok_ms": bench["stock_llm_8tok_ms"],
            "standalone_clean_16banks_ms": bench["standalone_clean_16banks_ms"],
            "pure_d2h_16layers_ms": bench["pure_d2h_16layers_ms"],
            "pcie_d2h_gbps": bench["pcie_d2h_gbps"],
            "pure_h2d_16layers_ms": bench["pure_h2d_16layers_ms"],
            "pcie_h2d_gbps": bench["pcie_h2d_gbps"],
            "pure_fullduplex_16layers_ms": bench["pure_fullduplex_16layers_ms"],
            "pcie_fullduplex_gbps": bench["pcie_fullduplex_gbps"],
            "regime1_concurrent_decode": bench["regime1_stats"],
            "regime2_standalone_prefill_vs_3stream_fullduplex_pcie": bench["regime2_stats"],
            "parity_errors": bench["parity_errors"],
            "merkle_mismatches": bench["merkle_mismatches"],
            "logit_mismatches": bench["logit_mismatches"],
            "kill_caught": bench["kill_omit_uncompute_caught"],
        },
        "part2_28layer_rollout": {
            "prompt_toks": roll["prompt_toks"],
            "layers_selfcat": roll["layers_selfcat"],
            "h2o_budget_kept_toks": roll["h2o_budget_kept_toks"],
            "h2o_recent_window": roll["h2o_recent_window"],
            "h2o_prefix_kept": roll["h2o_prefix_kept"],
            "stock_prefill_ms": roll["stock_prefill_ms"],
            "selfcat_28l_prefill_ms": roll["selfcat_28l_prefill_ms"],
            "logit_152k_cos_sim": roll["logit_152k_cos_sim"],
            "logit_max_abs_diff": roll["logit_max_abs_diff"],
            "gen_exact_matches": f"{roll['gen_exact_matches']}/{roll['n_gen']}",
            "stock_decoded": roll["stock_decoded"],
            "selfcat_28l_decoded": roll["selfcat_28l_decoded"],
            "h2o_top50_logit_cos": roll["h2o_top50_logit_cos"],
            "h2o_recency50_logit_cos": roll["h2o_recency50_logit_cos"],
            "h2o_bot50_logit_cos": roll["h2o_bot50_logit_cos"],
            "h2o_top50_decoded": roll["h2o_top50_decoded"],
            "h2o_recency50_decoded": roll["h2o_recency50_decoded"],
            "h2o_bot50_decoded": roll["h2o_bot50_decoded"],
            "weights_bit_exact": roll["qwen_9gb_weights_bit_exact"],
            "kill_caught": roll["kill_omit_uncompute_caught"],
        },
    }, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
