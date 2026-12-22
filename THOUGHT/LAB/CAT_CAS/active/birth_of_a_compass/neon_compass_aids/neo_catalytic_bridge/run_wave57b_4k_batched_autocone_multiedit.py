#!/usr/bin/env python3
"""run_wave57b_4k_batched_autocone_multiedit.py - Wave 57B: Real ~4K (3,800+ tok, 93%+ Populated)
All-28-Layer Qwen2.5-7B Sparse-Batched B=8 Auto-Cone Engine + Sequential Committed Multi-Edit (v0->v1->v2).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave57b_4k_batched_autocone_multiedit.py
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
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave57b_4k_multiedit"
SRC_C = HERE / "qwen7b_4k_batched_autocone_multiedit.c"
OUT_JSON = HERE / "wave57b_4k_batched_autocone_multiedit_results.json"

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


def _build_4k_multiedit(alpha_city: str, gamma_city: str, beta_city: str, n_log_blocks: int = 58) -> Dict[str, str]:
    sys_hdr = (
        "<|im_start|>system\n"
        "You are a precise routing engine. Follow the exact dossier records and reply with only the single city name.<|im_end|>\n"
        "<|im_start|>user\n"
    )
    # Turn 1: UNTOUCHED Turn-1 Beta prior (strictly BEFORE both p_alpha and p_gamma!)
    turn1_beta = f"Prior archive record: Client Beta uses dispatch hub {beta_city}.\n"
    # Turn 2A: Edit 1 target (Alpha only, ZERO Beta/Gamma mention!)
    turn2_alpha = f"Active update clause A: Client Alpha uses dispatch hub {alpha_city}.\n"
    # Turn 2B: Edit 2 target (Gamma only, ZERO Beta/Alpha mention!)
    turn2_gamma = f"Active update clause B: Client Gamma uses dispatch hub {gamma_city}.\n"
    # Turn 3: Dense ~3,700-token operational telemetry log (ZERO hardcoded freeze range!)
    subsystems = ("cooling", "telemetry", "storage", "power", "optical", "timing", "relay", "backup")
    sectors = ("north", "south", "east", "west", "central", "orbital", "coastal", "alpine")
    middle = "".join(
        f"Audit block {k:03d} ({sectors[(k * 3) % 8]} {subsystems[k % 8]}): sensor frame {100 + k} nominal, "
        f"pressure {100 + (k % 5)}.{k % 9} kPa, intake {17 + (k % 6)}.{k % 7} C, "
        f"bus voltage 12.{k % 3} V, fan {1350 + (k % 11) * 20} rpm, "
        f"crc checksum verified zero retries across parity group {(k % 4) + 1}.\n"
        for k in range(1, n_log_blocks + 1)
    )
    qa = "Final routing request: What dispatch hub city does Client Alpha use? Reply with only the single city name.<|im_end|>\n<|im_start|>assistant\n"
    qg = "Final routing request: What dispatch hub city does Client Gamma use? Reply with only the single city name.<|im_end|>\n<|im_start|>assistant\n"
    qb = "Final routing request: What dispatch hub city does Client Beta use? Reply with only the single city name.<|im_end|>\n<|im_start|>assistant\n"
    return {
        "prefix": sys_hdr + turn1_beta + turn2_alpha + turn2_gamma + middle,
        "qa": qa,
        "qg": qg,
        "qb": qb,
        "stateless_no_beta": sys_hdr + turn2_alpha + turn2_gamma + qb,
    }


def _word(tok: Tokenizer, ids: List[int]) -> str:
    ws = re.findall(r"[A-Za-z]+", tok.decode(ids).strip())
    return ws[0] if ws else ""


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"

    bin_path = SCRATCH_DIR / "qwen7b_4k_batched_autocone_multiedit"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-ldl", "-lm", "-o", str(bin_path),
    ], check=True)
    hygiene = _audit_binary(bin_path)
    if hygiene["banned_avx_bmi_count"] != 0 or hygiene["shm_syms"]:
        raise RuntimeError(f"Hygiene failed: {hygiene}")

    tok = Tokenizer.from_file(str(tok_json))
    # v0: Alpha=Paris, Gamma=Rome, Beta=Berlin
    # v1: Alpha=London, Gamma=Rome, Beta=Berlin (Edit 1)
    # v2: Alpha=London, Gamma=Tokyo, Beta=Berlin (Edit 2 on top of committed v1!)
    d_v0 = _build_4k_multiedit("Paris", "Rome", "Berlin", n_log_blocks=58)
    d_v1 = _build_4k_multiedit("London", "Rome", "Berlin", n_log_blocks=58)
    d_v2 = _build_4k_multiedit("London", "Tokyo", "Berlin", n_log_blocks=58)

    id_v0 = tok.encode(d_v0["prefix"]).ids
    id_v1 = tok.encode(d_v1["prefix"]).ids
    id_v2 = tok.encode(d_v2["prefix"]).ids
    id_qa = tok.encode(d_v0["qa"]).ids
    id_qg = tok.encode(d_v0["qg"]).ids
    id_qb = tok.encode(d_v0["qb"]).ids
    id_st = tok.encode(d_v2["stateless_no_beta"]).ids

    if not (len(id_v0) == len(id_v1) == len(id_v2)):
        raise RuntimeError(f"Len mismatch: {len(id_v0)}/{len(id_v1)}/{len(id_v2)}")
    da = [i for i, (a, b) in enumerate(zip(id_v0, id_v1)) if a != b]
    dg = [i for i, (a, b) in enumerate(zip(id_v1, id_v2)) if a != b]
    if len(da) != 1 or len(dg) != 1:
        raise RuntimeError(f"Expected 1-tok edits, got da={da} dg={dg}")
    p_alpha, p_gamma = da[0], dg[0]
    for name, span_txt in (("alpha", tok.decode(id_v1[p_alpha : p_alpha + 2])), ("gamma", tok.decode(id_v2[p_gamma : p_gamma + 2]))):
        if "beta" in span_txt.lower() or "berlin" in span_txt.lower():
            raise RuntimeError(f"Beta leak in {name}: {span_txt!r}")

    paths = {}
    for k, ids in (("v0", id_v0), ("v1", id_v1), ("v2", id_v2), ("qa", id_qa), ("qg", id_qg), ("qb", id_qb), ("st", id_st)):
        fp = SCRATCH_DIR / f"{k}.csv"
        fp.write_text(",".join(str(x) for x in ids) + "\n", encoding="utf-8")
        paths[k] = fp

    r = subprocess.run([
        str(bin_path), "--run-4k-multiedit", str(packed_bin), str(meta_json),
        str(paths["v0"]), str(paths["v1"]), str(paths["v2"]),
        str(paths["qa"]), str(paths["qg"]), str(paths["qb"]), str(paths["st"]),
        str(p_alpha), str(p_gamma), "0.003",
    ], stdout=subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Wave 57B binary rc={r.returncode}\nSTDOUT:\n{r.stdout}")
    raw = json.loads(r.stdout.strip())

    T = int(raw["prefix_toks"])
    ord_w = [_word(tok, x) for x in raw["toks"]["ord"]]
    plain_w = [_word(tok, x) for x in raw["toks"]["plain"]]
    cat_w = [_word(tok, x) for x in raw["toks"]["cat"]]
    st_w = _word(tok, [int(raw["toks"]["stateless_beta"])])

    # Compare 2-edit ordinary (2 * ord_v2_full_ms for v0->v1 and v1->v2) AND 1-edit ordinary vs sparse-batched auto-cone!
    e1_plain_sp = round(raw["ord_v2_full_ms"] / raw["plain_e1_ms"], 2)
    e2_plain_sp = round(raw["ord_v2_full_ms"] / raw["plain_e2_ms"], 2)
    e1_cat_sp = round(raw["ord_v2_full_ms"] / raw["cat_e1_ms"], 2)
    e2_cat_sp = round(raw["ord_v2_full_ms"] / raw["cat_e2_ms"], 2)
    both_plain_sp = round((2.0 * raw["ord_v2_full_ms"]) / (raw["plain_e1_ms"] + raw["plain_e2_ms"]), 2)
    both_cat_sp = round((2.0 * raw["ord_v2_full_ms"]) / (raw["cat_e1_ms"] + raw["cat_e2_ms"]), 2)

    all_passed = bool(
        hygiene["banned_avx_bmi_count"] == 0
        and len(hygiene["shm_syms"]) == 0
        and T >= 3500
        and raw["weights_bit_exact"] is True
        and raw["kill_caught"] is True
        and raw["kv_roundtrip_bit_exact"] is True
        and ord_w == ["London", "Tokyo", "Berlin"]
        and plain_w == ["London", "Tokyo", "Berlin"]
        and cat_w == ["London", "Tokyo", "Berlin"]
        and st_w.lower() != "berlin"
        and min(raw["plain_cos_a"], raw["plain_cos_g"], raw["plain_cos_b"]) > 0.999
        and min(raw["cat_cos_a"], raw["cat_cos_g"], raw["cat_cos_b"]) > 0.999
        and both_plain_sp > 8.0
    )

    summary = {
        "prefix_toks": T,
        "kv_populated_pct": raw["kv_populated_pct"],
        "selfcat_v0_ms": raw["selfcat_v0_ms"],
        "ord_v2_full_ms": raw["ord_v2_full_ms"],
        "auto_cones": {
            "alpha": f"{raw['cone_alpha_toks']}/{T} ({round(100.0 * raw['cone_alpha_toks'] / T, 2)}%)",
            "gamma": f"{raw['cone_gamma_toks']}/{T} ({round(100.0 * raw['cone_gamma_toks'] / T, 2)}%)",
        },
        "sequential_v0_v1_v2_ms": {
            "ord_2_edits_equiv": round(2.0 * raw["ord_v2_full_ms"], 2),
            "plain_e1": raw["plain_e1_ms"],
            "plain_e2": raw["plain_e2_ms"],
            "cat_e1": raw["cat_e1_ms"],
            "cat_e2": raw["cat_e2_ms"],
            "pure_cat_tx_total": round(raw["cat_tx1_ms"] + raw["cat_tx2_ms"], 3),
        },
        "sparse_batched_b8_speedup_x": {
            "edit1_plain": e1_plain_sp,
            "edit2_plain": e2_plain_sp,
            "edit1_cat": e1_cat_sp,
            "edit2_cat": e2_cat_sp,
            "2edit_plain": both_plain_sp,
            "2edit_cat": both_cat_sp,
        },
        "v2_logit_cos_vs_4k_ord": {
            "plain": [raw["plain_cos_a"], raw["plain_cos_g"], raw["plain_cos_b"]],
            "cat": [raw["cat_cos_a"], raw["cat_cos_g"], raw["cat_cos_b"]],
        },
        "words_alpha_gamma_beta": {"ord": ord_w, "plain": plain_w, "cat": cat_w, "stateless_beta": st_w},
        "integrity": {
            "kv_roundtrip_bit_exact": raw["kv_roundtrip_bit_exact"],
            "weights_bit_exact": raw["weights_bit_exact"],
            "kill_caught": raw["kill_caught"],
        },
    }

    report = {
        "wave": "57B",
        "title": "Real ~4K (3,800+ tok, 93%+ Populated) All-28-Layer Qwen2.5-7B Sparse-Batched B=8 Auto-Cone Engine + Sequential Committed Multi-Edit (v0->v1->v2)",
        "research_gate": "diagnostic wave 57b 4k all-28-layer qwen2.5-7b sparse-batched b8 auto-cone engine and sequential committed multi-edit v0 v1 v2",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "binary_hygiene": hygiene,
        "summary": summary,
        "raw_gpu": raw,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "elapsed_s": report["elapsed_s"], "binary_hygiene": hygiene, "summary": summary}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
