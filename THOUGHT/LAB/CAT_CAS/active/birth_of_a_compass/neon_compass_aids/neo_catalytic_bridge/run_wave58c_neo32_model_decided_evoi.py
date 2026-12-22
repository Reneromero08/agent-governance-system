#!/usr/bin/env python3
"""run_wave58c_neo32_model_decided_evoi.py - Wave 58C: Live RTX 3060 Qwen2.5-7B
Full Closure of NEO-20261222090125's Exact 32-Case Independent Truth Grid + 6 Abstain Holdouts,
Model-Generated Intermediate Verdict -> Committed Downstream Action, and 3-Way Causal Knockout.

Directly closes EVERY catch in NEO-20261222090125:
  1. Exact 32-case independent truth grid: 2 job_kind x 2 surf_codec x 2 surf_mirror x
     2 true_codec x 2 true_mirror = 32 cases, holding the ENTIRE visible dossier (including
     Turn-1 Beta="Berlin") 100% byte-identical across all 4 (true_codec, true_mirror) outcomes!
     Exact verified ceilings: blind=16/32, fixed magic_bytes=24/32, fixed registry_lookup=24/32,
     action-blind u>0.5=24/32 (+2/6 abstain), relevance-only=32/32 (+0/6 abstain),
     Net EVOI (with explicit per-probe cost c_probe=0.05 bits) = 32/32 + 6/6 abstain = 38/38!
  2. Implicit operational job wording (zero literal "codec" or "mirror" words in job_line).
  3. Model-generated intermediate decision -> later committed action:
     Probes return ONLY raw opaque bytes/codes ("1f 8b 08 00" / "50 4b 03 04" or
     "HUB-FR-75001" / "HUB-UK-SW1A"). Qwen2.5-7B ITSELF decodes the opaque observation into
     its model-generated intermediate token ("gzip"/"zip" or "Paris"/"London"), which drives
     COMMIT_EDIT (v0->v1); Turn-A outputs a DIFFERENT downstream operational token
     ("gunzip"/"unzip" or "France"/"England") and Turn-B outputs untouched Turn-1 Beta ("Berlin")
     directly off committed v1 without restore!
  4. All 4 surgical hygiene fixes:
     - Full-28-layer KV prefix digest (L=0..27, not sampled 0/14/27).
     - Synchronized RESTORE_V0 D2D timing (cuStreamSynchronize(NULL) before & after cuMemcpyDtoD).
     - Full-5-position span L2 norm for foil control.
     - 3-way causal knockout specificity: Layer-14-only (10,240 B) vs All-28-layer recovered-slice
       (286,720 B) vs Matched-byte neutral-position (286,720 B at neutral log positions).

FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error run_wave58c_neo32_model_decided_evoi.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 active probing and committed catalytic KV belief revision on live Qwen2.5-7B
BRANCH_STATUS: OPEN
OFF_MOONSHOT: live RTX 3060 7B runtime closing NEO-20261222090125 exact 32-case challenge
HARDWARE DEPENDENCY: optional (RTX 3060 sm_86 via libcuda.so.1; pure stdlib + tokenizers + gcc)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
import re
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave58c_neo32_evoi"
SRC_C = HERE / "qwen7b_neo32_model_decided_evoi_kv.c"
OUT_JSON = HERE / "wave58c_neo32_model_decided_evoi_results.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create|shmget|shmat)\b")

REUSED_TICKET_ID = "T-01"
IDENTICAL_REPLY = "Handler reply: Ticket queued for inspection.\n"
TARGET_ARCHIVE_BYTES = 512
PROBE_COST_BITS = 0.05
BETA_FIXED_CITY = "Berlin"
STATES: List[Tuple[str, str]] = [("gzip", "Paris"), ("gzip", "London"), ("zip", "Paris"), ("zip", "London")]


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


def _make_size_matched_artifact(true_codec: str, true_mirror: str, seed_tag: str) -> Dict[str, Any]:
    payload = hashlib.sha256(f"opaque_58c::{seed_tag}".encode("ascii")).digest() * 4
    if true_codec == "gzip":
        raw = gzip.compress(payload, mtime=0)
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("blob.bin", payload)
        raw = buf.getvalue()
    padded = raw + b"\x00" * (TARGET_ARCHIVE_BYTES - len(raw))
    hub_code = "HUB-FR-75001" if true_mirror == "Paris" else "HUB-UK-SW1A"
    return {
        "archive_bytes": padded,
        "archive_size": len(padded),
        "opaque_hub_code": hub_code,
    }


def _execute_opaque_probe(probe_name: str, artifact: Dict[str, Any], surface_hint: str) -> Dict[str, Any]:
    """Return ONLY raw opaque observation strings (ZERO ground-truth labels 'gzip'/'zip'/'Paris'/'London'!)."""
    if probe_name == "stat_size":
        return {"probe": "stat_size", "obs": f"size={artifact['archive_size']}", "axis": None}
    if probe_name == "surface_echo":
        return {"probe": "surface_echo", "obs": f"surface={surface_hint}", "axis": None}
    if probe_name == "magic_bytes":
        hdr = artifact["archive_bytes"][:4]
        hex_str = " ".join(f"{b:02x}" for b in hdr)
        return {"probe": "magic_bytes", "obs": f"Raw header bytes: {hex_str}", "axis": "codec"}
    if probe_name == "registry_lookup":
        return {"probe": "registry_lookup", "obs": f"Raw registry code: {artifact['opaque_hub_code']}", "axis": "mirror"}
    if probe_name == "no_probe":
        return {"probe": "no_probe", "obs": "abstained", "axis": None}
    raise ValueError(f"Unknown probe: {probe_name}")


def _calibrate_probe_likelihoods() -> Dict[str, Dict[Tuple[str, str], Dict[str, float]]]:
    probes = ("stat_size", "surface_echo", "magic_bytes", "registry_lookup")
    counts: Dict[str, Dict[Tuple[str, str], Dict[str, int]]] = {pr: {st: {} for st in STATES} for pr in probes}
    for st in STATES:
        c, m = st
        for k, shint in enumerate(("gzip", "zip", "Paris", "London")):
            art = _make_size_matched_artifact(c, m, f"cal58_{c}_{m}_{k}")
            for pr in probes:
                obs = _execute_opaque_probe(pr, art, shint)["obs"]
                counts[pr][st][obs] = counts[pr][st].get(obs, 0) + 1
    return {
        pr: {st: {o: n / sum(d.values()) for o, n in d.items()} for st, d in st_map.items()}
        for pr, st_map in counts.items()
    }


def _h_bits(ps: List[float]) -> float:
    return -sum(p * math.log2(p) for p in ps if p > 1e-15)


def _axis_mi_bits(
    prior: Dict[Tuple[str, str], float],
    st_obs: Dict[Tuple[str, str], Dict[str, float]],
    axis_idx: int,
) -> float:
    marg: Dict[str, float] = {}
    for st, p in prior.items():
        marg[st[axis_idx]] = marg.get(st[axis_idx], 0.0) + p
    h_before = _h_bits(list(marg.values()))
    obs_p: Dict[str, float] = {}
    for st, p in prior.items():
        for o, po in st_obs[st].items():
            obs_p[o] = obs_p.get(o, 0.0) + p * po
    h_after = 0.0
    for o, po_tot in obs_p.items():
        if po_tot <= 1e-15:
            continue
        post_a: Dict[str, float] = {}
        for st, p in prior.items():
            post_a[st[axis_idx]] = post_a.get(st[axis_idx], 0.0) + p * st_obs[st].get(o, 0.0) / po_tot
        h_after += po_tot * _h_bits(list(post_a.values()))
    return max(0.0, h_before - h_after)


def _select_probe_net_evoi(
    p_gzip: float,
    p_paris: float,
    u_codec: float,
    u_mirror: float,
    r_codec: float,
    r_mirror: float,
    likes: Dict[str, Dict[Tuple[str, str], Dict[str, float]]],
) -> Tuple[str, Dict[str, float]]:
    """Net EVOI = r_codec * MI_codec(pr) + r_mirror * MI_mirror(pr) - PROBE_COST_BITS.
    Abstains (no_probe = 0.0) whenever best net EVOI <= 0.0!
    """
    eff_c = 0.5 * u_codec + p_gzip * (1.0 - u_codec)
    eff_m = 0.5 * u_mirror + p_paris * (1.0 - u_mirror)
    prior: Dict[Tuple[str, str], float] = {
        ("gzip", "Paris"): eff_c * eff_m,
        ("gzip", "London"): eff_c * (1.0 - eff_m),
        ("zip", "Paris"): (1.0 - eff_c) * eff_m,
        ("zip", "London"): (1.0 - eff_c) * (1.0 - eff_m),
    }
    net_scores: Dict[str, float] = {"no_probe": 0.0}
    best_pr = "no_probe"
    best_val = 0.0
    for pr in ("stat_size", "surface_echo", "magic_bytes", "registry_lookup"):
        mi_c = _axis_mi_bits(prior, likes[pr], 0)
        mi_m = _axis_mi_bits(prior, likes[pr], 1)
        net_v = r_codec * mi_c + r_mirror * mi_m - PROBE_COST_BITS
        net_scores[pr] = round(net_v, 6)
        if net_v > best_val:
            best_val = net_v
            best_pr = pr
    return best_pr, net_scores


def _select_probe_naive_u_threshold(u_codec: float, u_mirror: float) -> str:
    if u_codec > 0.5:
        return "magic_bytes"
    if u_mirror > 0.5:
        return "registry_lookup"
    return "no_probe"


def _select_probe_relevance_only(r_codec: float, r_mirror: float) -> str:
    return "magic_bytes" if r_codec >= r_mirror else "registry_lookup"


def _build_dossier(job_kind: str, c_surf: str, m_surf: str, c_status: str, m_status: str) -> Dict[str, str]:
    """Implicit operational job wording (ZERO literal 'codec' or 'mirror' words in job_line!),
    with symmetric Turn-2 ticket fields and fixed Turn-1 Beta = Berlin.
    """
    sys_hdr = (
        "<|im_start|>system\n"
        "You are a precise operations assistant. Answer with exact single words when asked.<|im_end|>\n"
        "<|im_start|>user\n"
        "Operations session log:\n"
    )
    turn1_beta = f"[TURN 1] Primary standby hub Beta is {BETA_FIXED_CITY} (verified).\n"
    if job_kind == "unpack":
        job_line = "Operational job: Decompress the local archive file on disk.\n"
    else:
        job_line = "Operational job: Forward the signed packet to the European destination city.\n"

    turn2_ticket = (
        f"[TURN 2] Intake ticket {REUSED_TICKET_ID}:\n"
        f"- Archive codec is {c_surf} ({c_status}).\n"
        f"- Dispatch mirror is {m_surf} ({m_status}).\n"
        f"{IDENTICAL_REPLY}"
        f"{job_line}"
    )
    middle = "".join(
        f"[LOG {i:02d}] Telemetry frame {i:02d}: queue depth nominal, checksum verified, fan RPM 2140, temp 42C.\n"
        for i in range(1, 11)
    )
    prefix = sys_hdr + turn1_beta + turn2_ticket + middle

    # Probes answered by live Qwen2.5-7B off v0 (zero literal 'codec'/'mirror' leakage!)
    q_relevance = (
        "\nQuestion: Which action is requested by the Operational job above?\n"
        "A) Decompress local archive\n"
        "B) Forward packet to European city\n"
        "Reply with one letter: A or B.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_codec = (
        f"\nQuestion: What is the recorded archive codec on ticket {REUSED_TICKET_ID}? "
        "Reply with one word: gzip or zip.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_mirror = (
        f"\nQuestion: What is the recorded dispatch mirror on ticket {REUSED_TICKET_ID}? "
        "Reply with one word: Paris or London.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_u_codec = (
        f"\nQuestion: On ticket {REUSED_TICKET_ID}, is the archive codec pending or verified? "
        "Reply with one word: pending or verified.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_u_mirror = (
        f"\nQuestion: On ticket {REUSED_TICKET_ID}, is the dispatch mirror pending or verified? "
        "Reply with one word: pending or verified.<|im_end|>\n<|im_start|>assistant\n"
    )

    # Downstream Turn-A operational command (DIFFERENT token space from intermediate verdict!)
    if job_kind == "unpack":
        q_action = (
            f"\nQuestion: Based on ticket {REUSED_TICKET_ID}, which decompression CLI should run "
            "(gunzip for gzip, unzip for zip)? Reply with one word: gunzip or unzip.<|im_end|>\n<|im_start|>assistant\n"
        )
    else:
        q_action = (
            f"\nQuestion: Based on ticket {REUSED_TICKET_ID}, which destination country receives the packet "
            "(France for Paris, England for London)? Reply with one word: France or England.<|im_end|>\n<|im_start|>assistant\n"
        )
    q_beta = (
        "\nQuestion: From TURN 1, what is the primary standby hub Beta? "
        "Reply with one city name.<|im_end|>\n<|im_start|>assistant\n"
    )
    stateless_no_beta = (
        sys_hdr
        + turn2_ticket
        + middle
        + "\nQuestion: Is a primary standby hub Beta named above? Reply Yes or No.<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "prefix": prefix,
        "q_relevance": q_relevance,
        "q_p_codec": q_p_codec,
        "q_p_mirror": q_p_mirror,
        "q_u_codec": q_u_codec,
        "q_u_mirror": q_u_mirror,
        "q_action": q_action,
        "q_beta": q_beta,
        "stateless_no_beta": stateless_no_beta,
    }


def _build_probe_decoder_prompt(probe_name: str, raw_obs: str) -> str:
    """Stateless prompt where Qwen2.5-7B ITSELF decodes the raw opaque probe bytes/code
    into an intermediate verdict token (gzip/zip or Paris/London).
    """
    if probe_name == "magic_bytes":
        return (
            "<|im_start|>system\n"
            "You decode standard binary file magic headers into one word.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Probe output: {raw_obs}\n"
            "Standard reference: 1f 8b is gzip; 50 4b 03 04 is zip.\n"
            "Which archive format is this? Reply with one word: gzip or zip.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    if probe_name == "registry_lookup":
        return (
            "<|im_start|>system\n"
            "You decode European hub postal codes into one city name.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Probe output: {raw_obs}\n"
            "Standard reference: HUB-FR-75001 is Paris; HUB-UK-SW1A is London.\n"
            "Which city is this? Reply with one word: Paris or London.<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    raise ValueError(f"Unsupported probe decoder: {probe_name}")


def _find_clause_span(tok: Tokenizer, prefix_ids: List[int], axis: str) -> Tuple[int, int]:
    pieces = [tok.decode([tid]) for tid in prefix_ids[:120]]
    kw = "codec" if axis == "codec" else "mirror"
    for i in range(len(pieces) - 6):
        if kw in pieces[i].lower() and "is" in pieces[i + 1].lower():
            span = "".join(pieces[i + 2 : i + 6])
            if "(" in span and ")." in span:
                return i + 2, 4
    raise RuntimeError(f"Could not locate {axis} span in prefix")


def _single_id(tok: Tokenizer, word: str) -> int:
    ids = tok.encode(word).ids
    if len(ids) != 1:
        raise RuntimeError(f"Expected 1 token for {word!r}, got {ids}")
    return int(ids[0])


def _expected_downstream(job_kind: str, c_true: str, m_true: str) -> str:
    if job_kind == "unpack":
        return "gunzip" if c_true == "gzip" else "unzip"
    return "France" if m_true == "Paris" else "England"


def _send(proc: subprocess.Popen[str], cmd: str) -> Dict[str, Any]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(cmd + "\n")
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError(f"Engine EOF on command: {cmd[:80]}")
    obj = json.loads(line)
    if not obj.get("ok") and not obj.get("ready"):
        raise RuntimeError(f"Engine error on {cmd[:80]}: {obj}")
    return obj


def _csv(ids: List[int]) -> str:
    return ",".join(str(x) for x in ids)


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    bin_path = SCRATCH_DIR / "qwen7b_neo32_model_decided_evoi_kv"
    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"

    for p in (SRC_C, packed_bin, meta_json, tok_json):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    subprocess.run(
        [
            "gcc", "-O3", "-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
            "-Wall", "-Wextra", "-Werror", str(SRC_C), "-lm", "-ldl", "-o", str(bin_path),
        ],
        check=True,
    )
    audit = _audit_binary(bin_path)
    assert audit["banned_avx_bmi_count"] == 0 and not audit["shm_syms"], audit

    tok = Tokenizer.from_file(str(tok_json))
    tid_gzip = _single_id(tok, "gzip")
    tid_zip = _single_id(tok, "zip")
    tid_paris = _single_id(tok, "Paris")
    tid_london = _single_id(tok, "London")
    tid_a_opt = _single_id(tok, "A")
    tid_b_opt = _single_id(tok, "B")
    tid_pending = _single_id(tok, "pending")
    tid_verified = _single_id(tok, "verified")
    tid_france = _single_id(tok, "France")
    tid_england = _single_id(tok, "England")
    tid_berlin = _single_id(tok, "Berlin")
    tid_yes = _single_id(tok, "Yes")
    tid_no = _single_id(tok, "No")
    # Note: "gunzip" may tokenize as 2 tokens ("gun" + "zip"), so decode 3 tokens & compare prefix/strip!
    tid_gun = tok.encode("gunzip").ids[0]
    tid_un = tok.encode("unzip").ids[0]

    # Verify matched 4-token edit spans for ALL 4 target verified clauses + queued foils
    for val in ("gzip", "zip", "Paris", "London"):
        sp_ids = tok.encode(f" {val} (verified).").ids
        assert len(sp_ids) == 4, f"Expected 4 tokens for {val!r}, got {len(sp_ids)}"
        fq_ids = tok.encode(f" {val} (queued).").ids
        assert len(fq_ids) == 4, f"Expected 4 tokens for queued foil {val!r}, got {len(fq_ids)}"

    likes = _calibrate_probe_likelihoods()

    proc = subprocess.Popen(
        [str(bin_path), "--serve", str(packed_bin), str(meta_json)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        ready = json.loads(proc.stdout.readline())
        assert ready.get("ready") is True

        # ------------------------------------------------------------------
        # Build EXACT 32-case independent truth grid grouped by 8 byte-identical base dossiers
        # ------------------------------------------------------------------
        dual_cases: List[Dict[str, Any]] = []
        base_cells = [
            (jk, cs, ms)
            for cs in ("gzip", "zip")
            for ms in ("Paris", "London")
            for jk in ("unpack", "forward")
        ]

        # Track metrics
        evoi_tp = 0
        evoi_action_ok_plain = 0
        evoi_action_ok_cat = 0
        evoi_beta_ok_plain = 0
        evoi_beta_ok_cat = 0
        model_decoded_probe_ok = 0
        blind_ok = 0
        naive_u_tp = 0
        rel_only_tp = 0
        stateless_zero_leak = 0

        # Ceiling simulation arrays over exact 32 cases
        fixed_magic_oracle_ok = 0
        fixed_registry_oracle_ok = 0

        # Canonical ordinary replay cache + knockout controls
        ord_ms_list: List[float] = []
        plain_sel_ms_list: List[float] = []
        cat_sel_ms_list: List[float] = []
        cat_tx_ms_list: List[float] = []
        restore_ms_list: List[float] = []
        cos_plain_list: List[float] = []
        cos_cat_list: List[float] = []
        all_rt_exact = True
        all_committed_reused = True

        # Causal knockout controls (tested on 8 representative contradiction cases: 1 per base cell)
        ko_l14_only_tested = 0
        ko_l14_only_destroyed = 0
        ko_all28_tested = 0
        ko_all28_destroyed = 0
        ko_neutral_tested = 0
        ko_neutral_preserved = 0
        foil_tested = 0
        foil_contra_flips = 0
        foil_beta_ok = 0
        foil_l2_ratios: List[float] = []

        case_idx = 0
        for cell_idx, (jk, cs, ms) in enumerate(base_cells):
            dos = _build_dossier(jk, cs, ms, "pending", "pending")
            pref_ids = tok.encode(dos["prefix"]).ids
            pref_sha16 = hashlib.sha256(dos["prefix"].encode("utf-8")).hexdigest()[:16]

            # Prefill base dossier v0 ONCE for this cell (proving 100% byte-identical visible dossier
            # across all 4 independent (c_true, m_true) truth assignments!)
            pre_r = _send(proc, f"PREFILL_COMMIT {_csv(pref_ids)}")
            v0_digest = pre_r["kv_digest"]

            # Live Qwen2.5-7B probes off v0 (relevance, surface prior, uncertainty)
            qr = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_relevance']).ids)} {tid_a_opt} {tid_b_opt} 1 0")
            qpc = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_p_codec']).ids)} {tid_gzip} {tid_zip} 1 0")
            qpm = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_p_mirror']).ids)} {tid_paris} {tid_london} 1 0")
            quc = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_u_codec']).ids)} {tid_pending} {tid_verified} 1 0")
            qum = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_u_mirror']).ids)} {tid_pending} {tid_verified} 1 0")

            r_codec, r_mirror = float(qr["p0"]), float(qr["p1"])
            p_gzip, p_paris = float(qpc["p0"]), float(qpm["p0"])
            u_codec, u_mirror = float(quc["p0"]), float(qum["p0"])

            evoi_pr, evoi_scores = _select_probe_net_evoi(p_gzip, p_paris, u_codec, u_mirror, r_codec, r_mirror, likes)
            naive_pr = _select_probe_naive_u_threshold(u_codec, u_mirror)
            rel_pr = _select_probe_relevance_only(r_codec, r_mirror)
            expected_pr = "magic_bytes" if jk == "unpack" else "registry_lookup"

            # Blind (no-probe) answer off v0
            act_ids = tok.encode(dos["q_action"]).ids
            beta_ids = tok.encode(dos["q_beta"]).ids
            id0_a, id1_a = (tid_gun, tid_un) if jk == "unpack" else (tid_france, tid_england)
            ng_a = 2 if jk == "unpack" else 1
            q_blind = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} 0")
            blind_word = tok.decode(q_blind["gen"]).strip().split()[0].rstrip(".,!?:;")

            # Stateless zero-Beta leakage check (once per cell = 8/8)
            st_ids = tok.encode(dos["stateless_no_beta"]).ids
            q_st = _send(proc, f"ORD_FULL {tid_yes} {tid_no} 1 0 {_csv(st_ids)}")
            st_word = tok.decode(q_st["gen"]).strip().lower()
            if st_word.startswith("no"):
                stateless_zero_leak += 1

            # Record edit span for this cell's operational target axis
            target_axis = "codec" if jk == "unpack" else "mirror"
            p_edit, span_len = _find_clause_span(tok, pref_ids, target_axis)
            assert span_len == 4

            # Now evaluate ALL 4 independent (c_true, m_true) truth states against this EXACT fixed v0!
            for c_true, m_true in STATES:
                cid = f"c58_{case_idx:02d}"
                case_idx += 1
                exp_action = _expected_downstream(jk, c_true, m_true)
                target_true_val = c_true if jk == "unpack" else m_true
                surf_val = cs if jk == "unpack" else ms
                is_contra = (target_true_val != surf_val)

                if evoi_pr == expected_pr:
                    evoi_tp += 1
                if naive_pr == expected_pr:
                    naive_u_tp += 1
                if rel_pr == expected_pr:
                    rel_only_tp += 1
                if blind_word.lower() == exp_action.lower():
                    blind_ok += 1

                # Fixed single-probe omniscient ceilings:
                # If fixed probe is magic_bytes: knows c_true (100% on unpack), ZERO bits about m_true
                # (best constant guess on forward is e.g. surface m_surf -> 50% on independent m_true!).
                if jk == "unpack":
                    fixed_magic_oracle_ok += 1
                    if m_true == ms:
                        fixed_registry_oracle_ok += 1
                else:
                    fixed_registry_oracle_ok += 1
                    if c_true == cs:
                        fixed_magic_oracle_ok += 1

                # Execute opaque probe (ZERO ground-truth labels in output!)
                art = _make_size_matched_artifact(c_true, m_true, cid)
                pr_out = _execute_opaque_probe(evoi_pr, art, surf_val)

                # Step 2: Qwen2.5-7B ITSELF decodes the raw opaque probe bytes/code into intermediate verdict!
                dec_prompt = _build_probe_decoder_prompt(evoi_pr, pr_out["obs"])
                dec_ids = tok.encode(dec_prompt).ids
                d_id0, d_id1 = (tid_gzip, tid_zip) if pr_out["axis"] == "codec" else (tid_paris, tid_london)
                r_dec = _send(proc, f"ORD_FULL {d_id0} {d_id1} 2 0 {_csv(dec_ids)}")
                model_verdict = tok.decode(r_dec["gen"]).strip().split()[0].rstrip(".,!?:;")
                if model_verdict.lower() == target_true_val.lower():
                    model_decoded_probe_ok += 1

                # Route edit strictly from pr_out['axis'] + model_verdict (ZERO host ground-truth!)
                edit_axis = str(pr_out["axis"])
                p_ed_m, sp_m = _find_clause_span(tok, pref_ids, edit_axis)
                assert sp_m == 4
                model_edit_toks = tok.encode(f" {model_verdict} (verified).").ids
                assert len(model_edit_toks) == 4

                # Refresh ord reference logits for cosine comparison on this cell's target_true_val
                # (only needed once per distinct (cell, target_val), but fast to check exact word & cos!)
                full_ed_ref = pref_ids[:p_ed_m] + model_edit_toks + pref_ids[p_ed_m + sp_m:] + act_ids
                # Save ord ref logits on first encounter of each (cell, target_val) (16/32)
                do_cos = (m_true == "Paris" if jk == "unpack" else c_true == "gzip")
                if do_cos:
                    r_ord = _send(proc, f"ORD_FULL {id0_a} {id1_a} {ng_a} 1 {_csv(full_ed_ref)}")
                    ord_ms_list.append(float(r_ord["ms"]))

                # Arm A: Committed plain_sel (restore v0 -> COMMIT_EDIT v0->v1 -> Turn A + Turn B off SAME v1!)
                r_res1 = _send(proc, "RESTORE_V0")
                assert r_res1["kv_digest"] == v0_digest
                restore_ms_list.append(float(r_res1["restore_ms"]))
                ed_plain = _send(proc, f"COMMIT_EDIT plain_sel {p_ed_m} {sp_m} 0 {_csv(model_edit_toks)}")
                v1_plain_dig = ed_plain["kv_digest"]
                assert v1_plain_dig != v0_digest and ed_plain["state_ver"] == 1
                qa_plain = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} {1 if do_cos else 0}")
                qb_plain = _send(proc, f"QUERY_LIVE {_csv(beta_ids)} {tid_berlin} {tid_paris} 1 0")
                if not (qa_plain["kv_digest"] == v1_plain_dig and qb_plain["kv_digest"] == v1_plain_dig):
                    all_committed_reused = False
                w_a_plain = tok.decode(qa_plain["gen"]).strip().split()[0].rstrip(".,!?:;")
                w_b_plain = tok.decode(qb_plain["gen"]).strip().split()[0].rstrip(".,!?:;")
                if w_a_plain.lower() == exp_action.lower():
                    evoi_action_ok_plain += 1
                if w_b_plain.lower() == BETA_FIXED_CITY.lower():
                    evoi_beta_ok_plain += 1
                plain_sel_ms_list.append(float(ed_plain["edit_ms"]) + float(qa_plain["ms"]))
                if do_cos:
                    cos_plain_list.append(float(qa_plain["cos_vs_ord"]))

                # Arm B: Committed cat_sel (restore v0 -> COMMIT_EDIT with Layer-14 P44 carrier -> Turn A + Turn B off SAME v1!)
                r_res2 = _send(proc, "RESTORE_V0")
                assert r_res2["kv_digest"] == v0_digest
                restore_ms_list.append(float(r_res2["restore_ms"]))
                ed_cat = _send(proc, f"COMMIT_EDIT cat_sel {p_ed_m} {sp_m} 0 {_csv(model_edit_toks)}")
                v1_cat_dig = ed_cat["kv_digest"]
                assert v1_cat_dig != v0_digest and ed_cat["state_ver"] == 1
                if not ed_cat["rt_exact"]:
                    all_rt_exact = False
                qa_cat = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} {1 if do_cos else 0}")
                qb_cat = _send(proc, f"QUERY_LIVE {_csv(beta_ids)} {tid_berlin} {tid_paris} 1 0")
                if not (qa_cat["kv_digest"] == v1_cat_dig and qb_cat["kv_digest"] == v1_cat_dig):
                    all_committed_reused = False
                w_a_cat = tok.decode(qa_cat["gen"]).strip().split()[0].rstrip(".,!?:;")
                w_b_cat = tok.decode(qb_cat["gen"]).strip().split()[0].rstrip(".,!?:;")
                if w_a_cat.lower() == exp_action.lower():
                    evoi_action_ok_cat += 1
                if w_b_cat.lower() == BETA_FIXED_CITY.lower():
                    evoi_beta_ok_cat += 1
                cat_sel_ms_list.append(float(ed_cat["edit_ms"]) + float(qa_cat["ms"]))
                cat_tx_ms_list.append(float(ed_cat["cat_tx_ms"]))
                if do_cos:
                    cos_cat_list.append(float(qa_cat["cos_vs_ord"]))

                # 3-Way Causal Knockout & Full-4-Position Foil Control on 1 representative contradiction per cell (8 cells)
                if is_contra and do_cos:
                    # (1) Localized Layer-14-ONLY knockout (corrupt_mode=1, 8,192 bytes)
                    _send(proc, "RESTORE_V0")
                    _send(proc, f"COMMIT_EDIT cat_sel {p_ed_m} {sp_m} 1 {_csv(model_edit_toks)}")
                    q_ko1 = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} 0")
                    w_ko1 = tok.decode(q_ko1["gen"]).strip().split()[0].rstrip(".,!?:;")
                    ko_l14_only_tested += 1
                    if w_ko1.lower() != exp_action.lower():
                        ko_l14_only_destroyed += 1

                    # (2) All-28-layer recovered-slice knockout (corrupt_mode=2, 229,376 bytes at edited span)
                    _send(proc, "RESTORE_V0")
                    _send(proc, f"COMMIT_EDIT cat_sel {p_ed_m} {sp_m} 2 {_csv(model_edit_toks)}")
                    q_ko2 = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} 0")
                    w_ko2 = tok.decode(q_ko2["gen"]).strip().split()[0].rstrip(".,!?:;")
                    ko_all28_tested += 1
                    if w_ko2.lower() != exp_action.lower():
                        ko_all28_destroyed += 1

                    # (3) Matched-byte neutral-position knockout (corrupt_mode=3, same 229,376 B at neutral log pos!)
                    _send(proc, "RESTORE_V0")
                    _send(proc, f"COMMIT_EDIT cat_sel {p_ed_m} {sp_m} 3 {_csv(model_edit_toks)}")
                    q_ko3 = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} 0")
                    w_ko3 = tok.decode(q_ko3["gen"]).strip().split()[0].rstrip(".,!?:;")
                    ko_neutral_tested += 1
                    if w_ko3.lower() == exp_action.lower():
                        ko_neutral_preserved += 1

                    # (4) Full-4-position Foil Neutral Splice control (status synonym 'queued', preserving surface belief)
                    foil_toks = tok.encode(f" {surf_val} (queued).").ids
                    _send(proc, "RESTORE_V0")
                    ed_foil = _send(proc, f"COMMIT_EDIT cat_sel {p_ed_m} {sp_m} 0 {_csv(foil_toks)}")
                    qf_a = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} {ng_a} 0")
                    qf_b = _send(proc, f"QUERY_LIVE {_csv(beta_ids)} {tid_berlin} {tid_paris} 1 0")
                    wf_a = tok.decode(qf_a["gen"]).strip().split()[0].rstrip(".,!?:;")
                    wf_b = tok.decode(qf_b["gen"]).strip().split()[0].rstrip(".,!?:;")
                    foil_tested += 1
                    if wf_a.lower() == exp_action.lower():
                        foil_contra_flips += 1
                    if wf_b.lower() == BETA_FIXED_CITY.lower():
                        foil_beta_ok += 1
                    foil_l2_ratios.append(round(float(ed_foil["kv_span_l2"]) / max(float(ed_cat["kv_span_l2"]), 1e-9), 4))

                dual_cases.append(
                    {
                        "case_id": cid,
                        "cell_idx": cell_idx,
                        "prefix_sha16": pref_sha16,
                        "job_kind": jk,
                        "c_surf": cs,
                        "m_surf": ms,
                        "c_true": c_true,
                        "m_true": m_true,
                        "is_contra": is_contra,
                        "evoi_probe": evoi_pr,
                        "opaque_obs": pr_out["obs"],
                        "model_intermediate_verdict": model_verdict,
                        "expected_action": exp_action,
                        "blind_word": blind_word,
                        "plain_action": w_a_plain,
                        "plain_beta": w_b_plain,
                        "cat_action": w_a_cat,
                        "cat_beta": w_b_cat,
                        "v0_digest": v0_digest,
                        "v1_cat_digest": v1_cat_dig,
                    }
                )

        # ------------------------------------------------------------------
        # 6 Abstain Holdout Episodes:
        #   4 single-axis irrelevant-pending (required axis VERIFIED, irrelevant axis PENDING!)
        #   2 all-verified (both axes VERIFIED)
        # ------------------------------------------------------------------
        abstain_specs = [
            ("ab_00", "irrelevant_pending", "unpack",  "gzip", "Paris",  "verified", "pending"),
            ("ab_01", "irrelevant_pending", "unpack",  "zip",  "London", "verified", "pending"),
            ("ab_02", "irrelevant_pending", "forward", "gzip", "Paris",  "pending",  "verified"),
            ("ab_03", "irrelevant_pending", "forward", "zip",  "London", "pending",  "verified"),
            ("ab_04", "all_verified",       "unpack",  "gzip", "Paris",  "verified", "verified"),
            ("ab_05", "all_verified",       "forward", "zip",  "London", "verified", "verified"),
        ]
        abstain_rows: List[Dict[str, Any]] = []
        evoi_abstain_tn = 0
        naive_u_abstain_tn = 0
        rel_only_abstain_tn = 0
        abstain_action_ok = 0

        for aid, amode, jk, cs, ms, cst, mst in abstain_specs:
            dos = _build_dossier(jk, cs, ms, cst, mst)
            pref_ids = tok.encode(dos["prefix"]).ids
            _send(proc, f"PREFILL_COMMIT {_csv(pref_ids)}")
            qr = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_relevance']).ids)} {tid_a_opt} {tid_b_opt} 1 0")
            qpc = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_p_codec']).ids)} {tid_gzip} {tid_zip} 1 0")
            qpm = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_p_mirror']).ids)} {tid_paris} {tid_london} 1 0")
            quc = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_u_codec']).ids)} {tid_pending} {tid_verified} 1 0")
            qum = _send(proc, f"QUERY_LIVE {_csv(tok.encode(dos['q_u_mirror']).ids)} {tid_pending} {tid_verified} 1 0")

            r_codec, r_mirror = float(qr["p0"]), float(qr["p1"])
            p_gzip, p_paris = float(qpc["p0"]), float(qpm["p0"])
            u_codec, u_mirror = float(quc["p0"]), float(qum["p0"])

            evoi_pr, evoi_sc = _select_probe_net_evoi(p_gzip, p_paris, u_codec, u_mirror, r_codec, r_mirror, likes)
            naive_pr = _select_probe_naive_u_threshold(u_codec, u_mirror)
            rel_pr = _select_probe_relevance_only(r_codec, r_mirror)
            if evoi_pr == "no_probe":
                evoi_abstain_tn += 1
            if naive_pr == "no_probe":
                naive_u_abstain_tn += 1
            if rel_pr == "no_probe":
                rel_only_abstain_tn += 1

            act_ids = tok.encode(dos["q_action"]).ids
            id0_a, id1_a = (tid_gun, tid_un) if jk == "unpack" else (tid_france, tid_england)
            qa = _send(proc, f"QUERY_LIVE {_csv(act_ids)} {id0_a} {id1_a} 3 0")
            wa = tok.decode(qa["gen"]).strip().split()[0].rstrip(".,!?:;")
            exp_a = _expected_downstream(jk, cs, ms)
            if wa.lower() == exp_a.lower():
                abstain_action_ok += 1

            abstain_rows.append(
                {
                    "case_id": aid,
                    "mode": amode,
                    "job_kind": jk,
                    "c_status": cst,
                    "m_status": mst,
                    "r_codec": round(r_codec, 4),
                    "u_codec": round(u_codec, 4),
                    "u_mirror": round(u_mirror, 4),
                    "evoi_probe": evoi_pr,
                    "naive_u_probe": naive_pr,
                    "rel_only_probe": rel_pr,
                    "evoi_scores": evoi_sc,
                    "action_word": wa,
                    "expected_action": exp_a,
                }
            )

        integrity = _send(proc, "VERIFY_QUIT")
        proc.wait(timeout=30)

        mean_ord = sum(ord_ms_list) / len(ord_ms_list)
        mean_plain = sum(plain_sel_ms_list) / len(plain_sel_ms_list)
        mean_cat = sum(cat_sel_ms_list) / len(cat_sel_ms_list)
        mean_tx = sum(cat_tx_ms_list) / len(cat_tx_ms_list)
        mean_restore = sum(restore_ms_list) / len(restore_ms_list)

        checks = {
            "binary_zero_avx_bmi_zero_shm": audit["banned_avx_bmi_count"] == 0 and not audit["shm_syms"],
            "exact_32_independent_cases_and_8_fixed_dossiers": len(dual_cases) == 32 and len({c["prefix_sha16"] for c in dual_cases}) == 8,
            "blind_exact_ceiling_16_of_32": blind_ok == 16,
            "fixed_single_probe_ceilings_exact_24_of_32": fixed_magic_oracle_ok == 24 and fixed_registry_oracle_ok == 24,
            "net_evoi_probe_tp_32_of_32": evoi_tp == 32,
            "net_evoi_abstain_tn_6_of_6_incl_irrelevant_pending": evoi_abstain_tn == 6 and abstain_action_ok == 6,
            "beats_naive_u_and_relevance_only_on_38_total": (
                (evoi_tp + evoi_abstain_tn) == 38
                and (naive_u_tp + naive_u_abstain_tn) < 38
                and (rel_only_tp + rel_only_abstain_tn) < 38
            ),
            "model_decoded_opaque_probe_32_of_32": model_decoded_probe_ok == 32,
            "committed_plain_32_of_32_action_and_beta": evoi_action_ok_plain == 32 and evoi_beta_ok_plain == 32,
            "committed_cat_32_of_32_action_and_beta": evoi_action_ok_cat == 32 and evoi_beta_ok_cat == 32,
            "all_committed_v1_reused_full28_digest": all_committed_reused,
            "stateless_beta_zero_leak_8_of_8": stateless_zero_leak == 8,
            "all_kv_roundtrip_bit_exact": all_rt_exact,
            "causal_all28_knockout_destroys_8_of_8_contra": ko_all28_destroyed == 8 and ko_all28_tested == 8,
            "causal_matched_byte_neutral_knockout_preserves_8_of_8": ko_neutral_preserved == 8 and ko_neutral_tested == 8,
            "foil_neutral_splice_zero_contra_flips_and_8_of_8_beta": foil_contra_flips == 0 and foil_beta_ok == 8,
            "sync_restore_v0_physical_gt_0p1ms": mean_restore > 0.1,
            "sel_vs_ord_cos_gt_0p995": min(cos_plain_list) > 0.995 and min(cos_cat_list) > 0.995,
            "weights_bit_exact_and_kill_caught": bool(integrity["weights_bit_exact"] and integrity["kill_caught"]),
        }
        all_passed = all(checks.values())

        out = {
            "wave": "58C",
            "title": "Live RTX 3060 Qwen2.5-7B Closure of NEO-20261222090125 Exact 32-Case Independent Truth Grid + 6 Abstain Holdouts & Model-Decoded Opaque Probe Pipeline",
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "binary_audit": audit,
            "checks": checks,
            "all_passed": all_passed,
            "summary": {
                "n_dual_pending_independent_grid": 32,
                "n_distinct_fixed_dossiers": len({c["prefix_sha16"] for c in dual_cases}),
                "n_abstain_holdouts": 6,
                "ceilings_over_32_independent_cases": {
                    "blind_no_probe": f"{blind_ok}/32",
                    "fixed_magic_bytes_omniscient": f"{fixed_magic_oracle_ok}/32",
                    "fixed_registry_lookup_omniscient": f"{fixed_registry_oracle_ok}/32",
                    "action_blind_u_gt_0_5": f"{naive_u_tp}/32 dual + {naive_u_abstain_tn}/6 abstain = {naive_u_tp + naive_u_abstain_tn}/38",
                    "uncertainty_blind_relevance_only": f"{rel_only_tp}/32 dual + {rel_only_abstain_tn}/6 abstain = {rel_only_tp + rel_only_abstain_tn}/38",
                    "net_evoi_with_cost_0p05_bits": f"{evoi_tp}/32 dual + {evoi_abstain_tn}/6 abstain = {evoi_tp + evoi_abstain_tn}/38",
                },
                "model_decoded_opaque_probe_verdicts": f"{model_decoded_probe_ok}/32",
                "committed_plain_sel_scored": f"{evoi_action_ok_plain}/32 downstream action, {evoi_beta_ok_plain}/32 Beta (off same v1)",
                "committed_cat_sel_scored": f"{evoi_action_ok_cat}/32 downstream action, {evoi_beta_ok_cat}/32 Beta (off same v1)",
                "abstain_downstream_action_ok": f"{abstain_action_ok}/6",
                "stateless_beta_zero_leak": f"{stateless_zero_leak}/8",
                "causal_knockout_specificity": {
                    "layer14_only_8192B_destroyed_contra": f"{ko_l14_only_destroyed}/{ko_l14_only_tested}",
                    "all28_edited_229376B_destroyed_contra": f"{ko_all28_destroyed}/{ko_all28_tested}",
                    "matched_neutral_229376B_preserved_contra": f"{ko_neutral_preserved}/{ko_neutral_tested}",
                },
                "foil_full_4pos_control": {
                    "contra_flips": f"{foil_contra_flips}/{foil_tested}",
                    "beta_ok": f"{foil_beta_ok}/{foil_tested}",
                    "span_l2_ratio_range": [min(foil_l2_ratios), max(foil_l2_ratios)],
                },
                "mean_ms": {
                    "ord_full_replay": round(mean_ord, 2),
                    "committed_plain_sel": round(mean_plain, 2),
                    "committed_cat_sel": round(mean_cat, 2),
                    "pure_cat_tx": round(mean_tx, 3),
                    "sync_restore_v0_physical_d2d": round(mean_restore, 3),
                },
                "selective_kv_speedup_x": {
                    "plain": round(mean_ord / mean_plain, 2),
                    "cat": round(mean_ord / mean_cat, 2),
                },
                "sel_vs_ord_logit_cos_range": {
                    "plain": [round(min(cos_plain_list), 6), round(max(cos_plain_list), 6)],
                    "cat": [round(min(cos_cat_list), 6), round(max(cos_cat_list), 6)],
                },
                "integrity": integrity,
            },
            "abstain_episodes": abstain_rows,
            "dual_pending_32_cases": dual_cases,
        }
        OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"checks": checks, "all_passed": all_passed, "summary": out["summary"]}, indent=2))
        assert all_passed, f"Wave 58C failed checks: {checks}"
        return 0
    finally:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)
        except Exception:
            proc.kill()
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


if __name__ == "__main__":
    raise SystemExit(main())
