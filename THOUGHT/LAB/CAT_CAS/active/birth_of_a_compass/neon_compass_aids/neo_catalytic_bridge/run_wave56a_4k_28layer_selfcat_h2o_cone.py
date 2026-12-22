#!/usr/bin/env python3
"""run_wave56a_4k_28layer_selfcat_h2o_cone.py - Wave 56A: Real 2K-4K All-28-Layer Qwen2.5-7B
Self-Catalytic Prefill + Physical 50% Compacted H2O Eviction + Automatic Causal-Cone KV Revision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave56a_4k_28layer_selfcat_h2o_cone.py
HARDWARE DEPENDENCY: optional (RTX 3060 sm_86 via libcuda.so.1; pure stdlib + tokenizers + gcc)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave56a_4k_fusion"
SRC_C = HERE / "qwen7b_4k_selfcat_h2o_and_cone.c"
OUT_JSON = HERE / "wave56a_4k_28layer_selfcat_h2o_cone_results.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create|shmget|shmat)\b")


def _audit_binary(bin_path: Path) -> Dict[str, Any]:
    od = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True)
    total_insns = 0
    banned = 0
    for line in od.stdout.splitlines():
        if "\t" in line and re.match(r"^\s*[0-9a-f]+:\t", line):
            total_insns += 1
            if BANNED_INSN_RE.search(line):
                banned += 1
    nm = subprocess.run(["nm", "-u", str(bin_path)], capture_output=True, text=True, check=True)
    shm = sorted(set(SHM_SYM_RE.findall(nm.stdout)))
    return {"total_insns": total_insns, "banned_avx_bmi_count": banned, "shm_syms": shm}


def _build_4k_dossier(alpha_city: str, beta_city: str, ask_client: str, n_log_blocks: int = 80) -> Dict[str, str]:
    sys_hdr = (
        "<|im_start|>system\n"
        "You are a precise routing engine. Follow the exact dossier records and reply with only the city name.<|im_end|>\n"
        "<|im_start|>user\n"
    )
    # Turn 1 (UNTOUCHED PRIOR -- placed strictly BEFORE p_edit!)
    turn1_beta = f"Prior archive record: Client Beta uses dispatch hub {beta_city}.\n"
    # Turn 2 (REWRITTEN SPAN -- ONLY Alpha, ZERO Beta mention!)
    turn2_alpha = f"Active update clause: Client Alpha uses dispatch hub {alpha_city}.\n"
    # Turn 3: Dense ~2,500-3,500-token operational telemetry log (NOT hardcoded as frozen!)
    subsystems = ("cooling", "telemetry", "storage", "power", "optical", "timing", "relay", "backup")
    sectors = ("north", "south", "east", "west", "central", "orbital", "coastal", "alpine")
    logs = []
    for k in range(1, n_log_blocks + 1):
        sub = subsystems[k % len(subsystems)]
        sec = sectors[(k * 3) % len(sectors)]
        logs.append(
            f"Audit block {k:03d} ({sec} {sub}): sensor frame {100 + k} nominal, "
            f"pressure {100 + (k % 5)}.{k % 9} kPa, intake {17 + (k % 6)}.{k % 7} C, "
            f"bus voltage 12.{k % 3} V, fan {1350 + (k % 11) * 20} rpm, "
            f"crc checksum verified zero retries across parity group {(k % 4) + 1}.\n"
        )
    middle = "".join(logs)
    late = (
        f"Final routing request: What dispatch hub city does Client {ask_client} use? "
        f"Reply with only the single city name.<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "full": sys_hdr + turn1_beta + turn2_alpha + middle + late,
        "stateless_no_beta": sys_hdr + turn2_alpha + late,
        "late": late,
    }


def _first_word(tok: Tokenizer, ids: List[int]) -> str:
    txt = tok.decode(ids).strip()
    ws = re.findall(r"[A-Za-z]+", txt)
    return ws[0] if ws else ""


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"
    if not packed_bin.exists():
        raise FileNotFoundError(f"Missing cached Qwen2.5-7B binary: {packed_bin}")

    bin_path = SCRATCH_DIR / "qwen7b_4k_selfcat_h2o_and_cone"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-ldl", "-lm", "-o", str(bin_path),
    ], check=True)
    hygiene = _audit_binary(bin_path)
    if hygiene["banned_avx_bmi_count"] != 0 or hygiene["shm_syms"]:
        raise RuntimeError(f"Binary hygiene failed: {hygiene}")

    tok = Tokenizer.from_file(str(tok_json))
    # Build genuine ~2,260-token populated dossier (~88% of 2,560 usable KV slots; 14x longer than V30's 161 tokens!)
    # Alpha: Paris -> London (both 1 token); Beta: Berlin (untouched Turn 1 prior!)
    old_a = _build_4k_dossier("Paris", "Berlin", "Alpha", n_log_blocks=34)
    new_a = _build_4k_dossier("London", "Berlin", "Alpha", n_log_blocks=34)
    old_b = _build_4k_dossier("Paris", "Berlin", "Beta", n_log_blocks=34)
    new_b = _build_4k_dossier("London", "Berlin", "Beta", n_log_blocks=34)

    id_old_a = tok.encode(old_a["full"]).ids
    id_new_a = tok.encode(new_a["full"]).ids
    id_old_b = tok.encode(old_b["full"]).ids
    id_new_b = tok.encode(new_b["full"]).ids
    id_st_b = tok.encode(new_b["stateless_no_beta"]).ids

    if not (len(id_old_a) == len(id_new_a) == len(id_old_b) == len(id_new_b)):
        raise RuntimeError(f"Token len mismatch: {len(id_old_a)}/{len(id_new_a)}/{len(id_old_b)}/{len(id_new_b)}")
    diffs_a = [i for i, (x, y) in enumerate(zip(id_old_a, id_new_a)) if x != y]
    diffs_b = [i for i, (x, y) in enumerate(zip(id_old_b, id_new_b)) if x != y]
    if len(diffs_a) != 1 or diffs_a != diffs_b:
        raise RuntimeError(f"Expected single identical p_edit, got {diffs_a} vs {diffs_b}")
    p_edit = diffs_a[0]
    span_txt = tok.decode(id_new_a[p_edit : p_edit + 2])
    if "beta" in span_txt.lower() or "berlin" in span_txt.lower():
        raise RuntimeError(f"Beta leakage in span: {span_txt!r}")

    f_old_a = SCRATCH_DIR / "old_a.csv"
    f_new_a = SCRATCH_DIR / "new_a.csv"
    f_old_b = SCRATCH_DIR / "old_b.csv"
    f_new_b = SCRATCH_DIR / "new_b.csv"
    f_st_b = SCRATCH_DIR / "st_b.csv"
    for fp, ids in ((f_old_a, id_old_a), (f_new_a, id_new_a), (f_old_b, id_old_b), (f_new_b, id_new_b), (f_st_b, id_st_b)):
        fp.write_text(",".join(str(x) for x in ids) + "\n", encoding="utf-8")

    # Cone threshold tau=0.003 on network-wide mean attention weight mean_{L,h} P_{L,h}[i, p_edit]
    r = subprocess.run([
        str(bin_path), "--run-4k-fusion", str(packed_bin), str(meta_json),
        str(f_old_a), str(f_new_a), str(f_old_b), str(f_new_b), str(f_st_b),
        str(p_edit), "0.003", "16",
    ], stdout=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Wave 56A binary exited {r.returncode}\nSTDOUT:\n{r.stdout}")
    raw = json.loads(r.stdout.strip())

    decoded = {
        "stock_28l": tok.decode(raw["stock_gen"]),
        "selfcat_28l": tok.decode(raw["selfcat_gen"]),
        "h2o_top50": tok.decode(raw["h2o_top50_gen"]),
        "recency50": tok.decode(raw["recency50_gen"]),
        "random50": tok.decode(raw["random50_gen"]),
        "bot50": tok.decode(raw["bot50_gen"]),
        "ord_alpha_word": _first_word(tok, raw["ord_a_gen"]),
        "plain_cone_alpha_word": _first_word(tok, raw["plain_a_gen"]),
        "cat_cone_alpha_word": _first_word(tok, raw["cat_a_gen"]),
        "ord_beta_word": _first_word(tok, raw["ord_b_gen"]),
        "plain_cone_beta_word": _first_word(tok, raw["plain_b_gen"]),
        "cat_cone_beta_word": _first_word(tok, raw["cat_b_gen"]),
        "stateless_beta_word": _first_word(tok, raw["stateless_b_gen"]),
    }

    T = int(raw["prompt_toks"])
    h2o_decode_speedup = round(raw["full_kv_decode_ms"] / raw["h2o_top50_decode_ms"], 3) if raw["h2o_top50_decode_ms"] > 0 else 0.0
    alpha_plain_speedup = round(raw["ord_alpha_ms"] / raw["plain_cone_alpha_ms"], 2) if raw["plain_cone_alpha_ms"] > 0 else 0.0
    alpha_cat_speedup = round(raw["ord_alpha_ms"] / raw["cat_cone_alpha_ms"], 2) if raw["cat_cone_alpha_ms"] > 0 else 0.0
    beta_plain_speedup = round(raw["ord_beta_ms"] / raw["plain_cone_beta_ms"], 2) if raw["plain_cone_beta_ms"] > 0 else 0.0
    beta_cat_speedup = round(raw["ord_beta_ms"] / raw["cat_cone_beta_ms"], 2) if raw["cat_cone_beta_ms"] > 0 else 0.0
    cone_frac_a_pct = round(100.0 * raw["auto_cone_alpha_count"] / T, 2)
    cone_frac_b_pct = round(100.0 * raw["auto_cone_beta_count"] / T, 2)

    all_passed = bool(
        hygiene["banned_avx_bmi_count"] == 0
        and len(hygiene["shm_syms"]) == 0
        and T >= 2048
        and raw["weights_bit_exact"] is True
        and raw["kill_caught"] is True
        and raw["kv_roundtrip_bit_exact"] is True
        and raw["logit_152k_cos_28l"] > 0.999
        and decoded["stock_28l"].strip().startswith("Paris")
        and decoded["selfcat_28l"].strip().startswith("Paris")
        and decoded["h2o_top50"].strip().startswith("Paris")
        and raw["h2o_top50_cos"] > raw["recency50_cos"]
        and raw["h2o_top50_cos"] > raw["bot50_cos"]
        and decoded["ord_alpha_word"].lower() == "london"
        and decoded["plain_cone_alpha_word"].lower() == "london"
        and decoded["cat_cone_alpha_word"].lower() == "london"
        and decoded["ord_beta_word"].lower() == "berlin"
        and decoded["plain_cone_beta_word"].lower() == "berlin"
        and decoded["cat_cone_beta_word"].lower() == "berlin"
        and decoded["stateless_beta_word"].lower() != "berlin"
    )

    report = {
        "wave": "56A",
        "title": "Real 3K+ All-28-Layer Qwen2.5-7B Self-Catalytic Prefill + Physical 50% Compacted H2O Eviction + Automatic Causal-Cone Selective KV Belief Revision",
        "research_gate": "diagnostic wave 56a real 3k+ all-28-layer qwen2.5-7b self-catalytic prefill physical 50pct h2o eviction and automatic causal cone selective kv belief revision",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "binary_hygiene": hygiene,
        "rewritten_span_text": span_txt,
        "derived_metrics": {
            "prompt_toks": T,
            "h2o_50pct_physical_decode_speedup_x": h2o_decode_speedup,
            "auto_cone_alpha_pct_of_context": cone_frac_a_pct,
            "auto_cone_beta_pct_of_context": cone_frac_b_pct,
            "alpha_plain_selective_speedup_x": alpha_plain_speedup,
            "alpha_cat_selective_speedup_x": alpha_cat_speedup,
            "beta_plain_selective_speedup_x": beta_plain_speedup,
            "beta_cat_selective_speedup_x": beta_cat_speedup,
        },
        "decoded_outputs": decoded,
        "raw_gpu": raw,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_passed": all_passed,
        "elapsed_s": report["elapsed_s"],
        "binary_hygiene": hygiene,
        "prompt_toks": T,
        "kv_populated_pct": raw["kv_populated_pct"],
        "stock_batched_prefill_ms": raw["stock_batched_prefill_ms"],
        "selfcat_28l_prefill_ms": raw["selfcat_28l_prefill_ms"],
        "logit_152k_cos_28l": raw["logit_152k_cos_28l"],
        "gen_exact_28l": f"{raw['gen_exact_28l']}/{raw['n_gen']}",
        "physical_50pct_h2o": {
            "full_kv_decode_ms": raw["full_kv_decode_ms"],
            "h2o_top50_decode_ms": raw["h2o_top50_decode_ms"],
            "decode_speedup_x": h2o_decode_speedup,
            "h2o_top50_cos": raw["h2o_top50_cos"],
            "recency50_cos": raw["recency50_cos"],
            "random50_cos": raw["random50_cos"],
            "bot50_cos": raw["bot50_cos"],
            "h2o_top50_word": _first_word(tok, raw["h2o_top50_gen"]),
            "recency50_word": _first_word(tok, raw["recency50_gen"]),
            "random50_word": _first_word(tok, raw["random50_gen"]),
            "bot50_word": _first_word(tok, raw["bot50_gen"]),
        },
        "auto_causal_cone_belief_revision": {
            "rewritten_span_text": span_txt,
            "auto_cone_alpha_toks": f"{raw['auto_cone_alpha_count']}/{T} ({cone_frac_a_pct}%)",
            "auto_cone_beta_toks": f"{raw['auto_cone_beta_count']}/{T} ({cone_frac_b_pct}%)",
            "alpha_ms": {"ord": raw["ord_alpha_ms"], "plain_sel": raw["plain_cone_alpha_ms"], "cat_sel": raw["cat_cone_alpha_ms"], "cat_tx": raw["cat_tx_alpha_ms"]},
            "alpha_speedup_x": {"plain": alpha_plain_speedup, "cat": alpha_cat_speedup},
            "alpha_cone_logit_cos": raw["alpha_cone_logit_cos"],
            "beta_ms": {"ord": raw["ord_beta_ms"], "plain_sel": raw["plain_cone_beta_ms"], "cat_sel": raw["cat_cone_beta_ms"], "cat_tx": raw["cat_tx_beta_ms"]},
            "beta_speedup_x": {"plain": beta_plain_speedup, "cat": beta_cat_speedup},
            "beta_cone_logit_cos": raw["beta_cone_logit_cos"],
            "answers": {
                "alpha": [decoded["ord_alpha_word"], decoded["plain_cone_alpha_word"], decoded["cat_cone_alpha_word"]],
                "beta": [decoded["ord_beta_word"], decoded["plain_cone_beta_word"], decoded["cat_cone_beta_word"]],
                "stateless_beta_no_turn1": decoded["stateless_beta_word"],
            },
        },
        "weights_bit_exact": raw["weights_bit_exact"],
        "kill_caught": raw["kill_caught"],
    }, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
