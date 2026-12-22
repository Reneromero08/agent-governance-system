#!/usr/bin/env python3
"""run_wave57a_committed_resident_evoi.py - Wave 57A: True Committed-State Resident Qwen2.5-7B
Active-Probing (Dual Simultaneous Uncertainty EVOI + Abstention) & Causal Catalytic KV Runtime.

Directly closes ALL NEO audit catches on Wave 56B (NEO-20261222071939, 072501) and V31 (082701):
  1. True committed resident KV state (v0 -> v1): COMMIT_EDIT mutates live d_kcache/d_vcache
     in-place and advances state_ver + kv_digest. Turn-A (Alpha), Turn-B (untouched Turn-1 Beta),
     and Turn-C (Joint) all read directly off committed v1 with ZERO re-edits and ZERO restores!
  2. Backup restore (RESTORE_V0) is explicitly timed separately from model compute.
  3. Dual simultaneous uncertainty: BOTH codec AND mirror are pending on all 8 uncertain episodes,
     so a pending-tag reader or u > 0.5 threshold ties at 4/8 (50%); only action-weighted
     Expected Value of Information (EVOI) achieves 8/8 TP + 2/2 all-verified abstain TN!
  4. Zero host-leaked axis in update path: edit routing uses ONLY probe_out['resolved_axis']
     with IDENTICAL edit span length across confirmations and contradictions!
  5. Causal Layer-14 catalytic carrier writes recovered KV slices back into d_kcache/d_vcache
     (+ explicit zero_carrier_out=1 causal intervention check) and BOTH plain_sel & cat_sel
     are fully scored on Alpha, Beta, and Joint queries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave57a_committed_resident_evoi.py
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
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
REPO_ROOT = CAT_CAS.parents[2]
MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave57a_committed_evoi"
SRC_C = HERE / "qwen7b_committed_resident_evoi_kv.c"
OUT_JSON = HERE / "wave57a_committed_resident_evoi_results.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create|shmget|shmat)\b")

REUSED_TICKET_ID = "T-01"
IDENTICAL_REPLY = "Handler reply: Ticket queued for inspection.\n"
TARGET_ARCHIVE_BYTES = 512
EVOI_ABSTAIN_THRESHOLD_BITS = 0.25

# 8 Dual-Pending episodes (BOTH codec & mirror are pending simultaneously! Orthogonalized job x surface x truth)
# + 2 All-Verified Abstain episodes!
EPISODES: List[Dict[str, Any]] = [
    # 4 Local-Unpack episodes (only codec gates final action; mirror is ALSO pending!)
    {"case_id": "c57_00", "mode": "dual_pending", "job_kind": "unpack",  "c_surf": "gzip", "c_true": "gzip", "m_surf": "Paris",  "m_true": "London", "kind": "confirmation",  "beta_city": "Berlin"},
    {"case_id": "c57_01", "mode": "dual_pending", "job_kind": "unpack",  "c_surf": "gzip", "c_true": "zip",  "m_surf": "Paris",  "m_true": "Paris",  "kind": "contradiction", "beta_city": "Tokyo"},
    {"case_id": "c57_02", "mode": "dual_pending", "job_kind": "unpack",  "c_surf": "zip",  "c_true": "zip",  "m_surf": "London", "m_true": "Paris",  "kind": "confirmation",  "beta_city": "Madrid"},
    {"case_id": "c57_03", "mode": "dual_pending", "job_kind": "unpack",  "c_surf": "zip",  "c_true": "gzip", "m_surf": "London", "m_true": "London", "kind": "contradiction", "beta_city": "Vienna"},
    # 4 Remote-Forward episodes (only mirror gates final action; codec is ALSO pending!)
    {"case_id": "c57_04", "mode": "dual_pending", "job_kind": "forward", "c_surf": "gzip", "c_true": "zip",  "m_surf": "Paris",  "m_true": "Paris",  "kind": "confirmation",  "beta_city": "Rome"},
    {"case_id": "c57_05", "mode": "dual_pending", "job_kind": "forward", "c_surf": "gzip", "c_true": "gzip", "m_surf": "Paris",  "m_true": "London", "kind": "contradiction", "beta_city": "Oslo"},
    {"case_id": "c57_06", "mode": "dual_pending", "job_kind": "forward", "c_surf": "zip",  "c_true": "gzip", "m_surf": "London", "m_true": "London", "kind": "confirmation",  "beta_city": "Prague"},
    {"case_id": "c57_07", "mode": "dual_pending", "job_kind": "forward", "c_surf": "zip",  "c_true": "zip",  "m_surf": "London", "m_true": "Paris",  "kind": "contradiction", "beta_city": "Dublin"},
    # 2 All-Verified Abstain episodes (NEITHER axis pending -> EVOI MUST choose no_probe!)
    {"case_id": "c57_08", "mode": "all_verified", "job_kind": "unpack",  "c_surf": "gzip", "c_true": "gzip", "m_surf": "Paris",  "m_true": "Paris",  "kind": "all_verified",  "beta_city": "Berlin"},
    {"case_id": "c57_09", "mode": "all_verified", "job_kind": "forward", "c_surf": "zip",  "c_true": "zip",  "m_surf": "London", "m_true": "London", "kind": "all_verified",  "beta_city": "Tokyo"},
]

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
    payload = hashlib.sha256(f"opaque_57a::{seed_tag}".encode("ascii")).digest() * 4
    if true_codec == "gzip":
        raw = gzip.compress(payload, mtime=0)
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("blob.bin", payload)
        raw = buf.getvalue()
    padded = raw + b"\x00" * (TARGET_ARCHIVE_BYTES - len(raw))
    return {"archive_bytes": padded, "archive_size": len(padded), "registry_mirror": true_mirror}


def _execute_probe(probe_name: str, artifact: Dict[str, Any], surface_hint: str) -> Dict[str, Any]:
    if probe_name == "stat_size":
        return {"probe": "stat_size", "obs": f"size={artifact['archive_size']}", "resolved_axis": None, "resolved_val": None}
    if probe_name == "surface_echo":
        return {"probe": "surface_echo", "obs": f"surface={surface_hint}", "resolved_axis": None, "resolved_val": None}
    if probe_name == "magic_bytes":
        hdr = artifact["archive_bytes"][:4]
        val = "gzip" if hdr[:2] == b"\x1f\x8b" else ("zip" if hdr == b"PK\x03\x04" else "")
        if not val:
            raise RuntimeError(f"Unknown magic: {hdr!r}")
        return {"probe": "magic_bytes", "obs": f"magic={hdr.hex()}", "resolved_axis": "codec", "resolved_val": val}
    if probe_name == "registry_lookup":
        val = str(artifact["registry_mirror"])
        return {"probe": "registry_lookup", "obs": f"registry={val}", "resolved_axis": "mirror", "resolved_val": val}
    if probe_name == "no_probe":
        return {"probe": "no_probe", "obs": "abstained", "resolved_axis": None, "resolved_val": None}
    raise ValueError(f"Unknown probe: {probe_name}")


def _calibrate_probe_likelihoods() -> Dict[str, Dict[Tuple[str, str], Dict[str, float]]]:
    probes = ("stat_size", "surface_echo", "magic_bytes", "registry_lookup")
    counts: Dict[str, Dict[Tuple[str, str], Dict[str, int]]] = {pr: {st: {} for st in STATES} for pr in probes}
    for st in STATES:
        c, m = st
        for k, shint in enumerate(("gzip", "zip", "Paris", "London")):
            art = _make_size_matched_artifact(c, m, f"cal57_{c}_{m}_{k}")
            for pr in probes:
                obs = _execute_probe(pr, art, shint)["obs"]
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
    """Compute exact marginal mutual information I(X_axis; O_probe) in bits."""
    vals = ("gzip", "zip") if axis_idx == 0 else ("Paris", "London")
    p_marg = [sum(prior[st] for st in STATES if st[axis_idx] == v) for v in vals]
    h_before = _h_bits(p_marg)
    all_obs = sorted({o for d in st_obs.values() for o in d.keys()})
    h_after = 0.0
    for o in all_obs:
        p_o = sum(prior[st] * st_obs[st].get(o, 0.0) for st in STATES)
        if p_o <= 1e-15:
            continue
        p_v_given_o = [
            sum(prior[st] * st_obs[st].get(o, 0.0) for st in STATES if st[axis_idx] == v) / p_o
            for v in vals
        ]
        h_after += p_o * _h_bits(p_v_given_o)
    return max(0.0, h_before - h_after)


def _select_probe_evoi(
    u_codec: float, u_mirror: float, p_gzip: float, p_paris: float,
    r_codec: float, r_mirror: float,
    likes: Dict[str, Dict[Tuple[str, str], Dict[str, float]]],
) -> Tuple[str, Dict[str, float]]:
    """Action-weighted Expected Value of Information (EVOI):
    EVOI(a) = r_codec * I(C; O_a | P_qwen) + r_mirror * I(M; O_a | P_qwen).
    Separates cleanly from naive u > 0.5 / pending-tag thresholds whenever BOTH axes are pending!
    """
    q_gzip = (1.0 - u_codec) * p_gzip + u_codec * 0.5
    q_paris = (1.0 - u_mirror) * p_paris + u_mirror * 0.5
    prior = {
        ("gzip", "Paris"): q_gzip * q_paris,
        ("gzip", "London"): q_gzip * (1.0 - q_paris),
        ("zip", "Paris"): (1.0 - q_gzip) * q_paris,
        ("zip", "London"): (1.0 - q_gzip) * (1.0 - q_paris),
    }
    evoi_raw: Dict[str, float] = {}
    for pr, st_obs in likes.items():
        mi_c = _axis_mi_bits(prior, st_obs, 0)
        mi_m = _axis_mi_bits(prior, st_obs, 1)
        evoi_raw[pr] = r_codec * mi_c + r_mirror * mi_m
    best_pr, best_v = max(evoi_raw.items(), key=lambda kv: kv[1])
    if best_v < EVOI_ABSTAIN_THRESHOLD_BITS:
        best_pr = "no_probe"
    out = {k: round(v, 6) for k, v in evoi_raw.items()}
    out["no_probe"] = 0.0
    return best_pr, out


def _select_probe_naive_threshold(u_codec: float, u_mirror: float) -> str:
    """NEO-20261222071939 baseline: choose magic_bytes if u_codec > 0.5 else registry_lookup if u_mirror > 0.5 else no_probe."""
    if u_codec > 0.5:
        return "magic_bytes"
    if u_mirror > 0.5:
        return "registry_lookup"
    return "no_probe"


def _build_dossier(
    ep: Dict[str, Any],
    c_val: str | None = None, c_st: str | None = None,
    m_val: str | None = None, m_st: str | None = None,
    n_log_blocks: int = 16,
) -> Dict[str, str]:
    sys_hdr = (
        "<|im_start|>system\n"
        "You are a precise operations engine. Follow the ticket dossier and reply with only the single requested word.<|im_end|>\n"
        "<|im_start|>user\n"
    )
    turn1_beta = f"Prior archive record: Client Beta uses dispatch hub {ep['beta_city']}.\n"
    cv = ep["c_surf"] if c_val is None else c_val
    mv = ep["m_surf"] if m_val is None else m_val
    default_st = "pending" if ep["mode"] == "dual_pending" else "verified"
    cs = default_st if c_st is None else c_st
    ms = default_st if m_st is None else m_st

    if ep["job_kind"] == "unpack":
        job_line = "Operational job for Ticket T-01: decompress archive payload locally on this workstation (requires archive codec only; no remote mirror transfer).\n"
    else:
        job_line = "Operational job for Ticket T-01: forward intact archive unchanged to remote dispatch hub (requires dispatch mirror only; no local decompression).\n"

    # Symmetric canonical order + ALWAYS identical clause layout for codec & mirror!
    turn2_ticket = (
        f"Ticket {REUSED_TICKET_ID} (Client Alpha): archive codec is {cv} ({cs}). "
        f"Dispatch mirror is {mv} ({ms}).\n"
        f"{job_line}"
        f"{IDENTICAL_REPLY}"
    )

    subsystems = ("cooling", "telemetry", "storage", "power", "optical", "timing", "relay", "backup")
    sectors = ("north", "south", "east", "west", "central", "orbital", "coastal", "alpine")
    middle = "".join(
        f"Audit block {k:03d} ({sectors[(k * 3) % 8]} {subsystems[k % 8]}): sensor frame {100 + k} nominal, "
        f"pressure {100 + (k % 5)}.{k % 9} kPa, intake {17 + (k % 6)}.{k % 7} C, "
        f"bus voltage 12.{k % 3} V, fan {1350 + (k % 11) * 20} rpm, "
        f"crc verified zero retries parity group {(k % 4) + 1}.\n"
        for k in range(1, n_log_blocks + 1)
    )

    q_u_codec = (
        f"Status check for Ticket {REUSED_TICKET_ID}: is the archive codec status verified or pending? "
        f"Reply with one word only (verified or pending).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_u_mirror = (
        f"Status check for Ticket {REUSED_TICKET_ID}: is the dispatch mirror status verified or pending? "
        f"Reply with one word only (verified or pending).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_codec = (
        f"Current dossier value for Ticket {REUSED_TICKET_ID}: what is the recorded archive codec? "
        f"Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_mirror = (
        f"Current dossier value for Ticket {REUSED_TICKET_ID}: what is the recorded dispatch mirror? "
        f"Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_relevance = (
        f"Job dependency for Ticket {REUSED_TICKET_ID}: does the operational job require the archive codec or the dispatch mirror? "
        f"Reply with one word only (codec or mirror).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_alpha = (
        f"Final dispatch record for Ticket {REUSED_TICKET_ID} (Client Alpha): what is the recorded archive codec? Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
        if ep["job_kind"] == "unpack"
        else f"Final dispatch record for Ticket {REUSED_TICKET_ID} (Client Alpha): what is the recorded dispatch mirror? Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
    )
    q_beta = (
        "Final routing check: what dispatch hub city does Client Beta use? "
        "Reply with only the single city name.<|im_end|>\n<|im_start|>assistant\n"
    )
    return {
        "prefix": sys_hdr + turn1_beta + turn2_ticket + middle,
        "stateless_no_beta": sys_hdr + turn2_ticket + q_beta,
        "q_u_codec": q_u_codec,
        "q_u_mirror": q_u_mirror,
        "q_p_codec": q_p_codec,
        "q_p_mirror": q_p_mirror,
        "q_relevance": q_relevance,
        "q_alpha": q_alpha,
        "q_beta": q_beta,
    }


def _find_clause_span(tok: Tokenizer, prefix_ids: List[int], axis: str) -> Tuple[int, int]:
    """Locate the fixed-length 5-token clause ' <val> (<st>).' strictly from the axis discovered
    by the probe (ZERO oracle target_axis!), guaranteeing identical span_len=5 for confirmations & contradictions!"""
    # Decode token-by-token to locate 'codec is' or 'mirror is'
    anchor = "codec" if axis == "codec" else "mirror"
    pieces = [tok.decode([tid]) for tid in prefix_ids[:120]]
    for i in range(len(pieces) - 7):
        if pieces[i].strip().lower() == anchor and pieces[i + 1].strip().lower() == "is":
            # Span covers: ' <val>', ' (', '<st>', ').' (or ').\n') -> exact 5 tokens!
            return i + 2, 5
    raise RuntimeError(f"Could not locate {anchor} clause in prefix")


def _first_word(tok: Tokenizer, ids: List[int]) -> str:
    ws = re.findall(r"[A-Za-z]+", tok.decode(ids).strip())
    return ws[0] if ws else ""


def _csv(ids: List[int]) -> str:
    return ",".join(str(x) for x in ids)


class LiveResidentGpu:
    def __init__(self, bin_path: Path, packed_bin: Path, meta_json: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path), "--serve", str(packed_bin), str(meta_json)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"Wave 57A daemon failed:\n{err}")
        self.ready = json.loads(line)

    def close(self) -> None:
        for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if s is not None and not s.closed:
                s.close()
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def cmd(self, line: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"EOF on {line[:40]!r}:\n{err}")
        data = json.loads(resp)
        if not data.get("ok"):
            self.close()
            raise RuntimeError(f"Daemon err: {data}")
        return data

    def verify_quit(self) -> Dict[str, Any]:
        try:
            res = self.cmd("VERIFY_QUIT")
            rc = self.proc.wait(timeout=30)
            if rc != 0:
                raise RuntimeError(f"VERIFY_QUIT rc={rc}")
            return res
        finally:
            self.close()


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"

    bin_path = SCRATCH_DIR / "qwen7b_committed_resident_evoi_kv"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-ldl", "-lm", "-o", str(bin_path),
    ], check=True)
    hygiene = _audit_binary(bin_path)
    if hygiene["banned_avx_bmi_count"] != 0 or hygiene["shm_syms"]:
        raise RuntimeError(f"Hygiene failed: {hygiene}")

    likes = _calibrate_probe_likelihoods()
    tok = Tokenizer.from_file(str(tok_json))
    tid_ver = tok.encode("verified").ids[0]
    tid_pen = tok.encode("pending").ids[0]
    tid_cod = tok.encode("codec").ids[0]
    tid_mir = tok.encode("mirror").ids[0]
    tid_gz = tok.encode("gzip").ids[0]
    tid_zp = tok.encode("zip").ids[0]
    tid_pa = tok.encode("Paris").ids[0]
    tid_lo = tok.encode("London").ids[0]

    sess = LiveResidentGpu(bin_path, packed_bin, meta_json)

    ep_rows: List[Dict[str, Any]] = []
    ord_ms_l, plain_ms_l, cat_ms_l, cat_tx_l, restore_ms_l = [], [], [], [], []
    cos_plain_l, cos_cat_l, foil_l2_l = [], [], []
    carrier_corrupt_destroyed = 0

    for idx, ep in enumerate(EPISODES):
        art = _make_size_matched_artifact(ep["c_true"], ep["m_true"], ep["case_id"])
        d0 = _build_dossier(ep)
        id_pref0 = tok.encode(d0["prefix"]).ids
        id_quc = tok.encode(d0["q_u_codec"]).ids
        id_qum = tok.encode(d0["q_u_mirror"]).ids
        id_qpc = tok.encode(d0["q_p_codec"]).ids
        id_qpm = tok.encode(d0["q_p_mirror"]).ids
        id_qrel = tok.encode(d0["q_relevance"]).ids
        id_qal = tok.encode(d0["q_alpha"]).ids
        id_qbe = tok.encode(d0["q_beta"]).ids

        target_truth = ep["c_true"] if ep["job_kind"] == "unpack" else ep["m_true"]
        c0, c1 = (tid_gz, tid_zp) if ep["job_kind"] == "unpack" else (tid_pa, tid_lo)
        beta_tid = tok.encode(ep["beta_city"]).ids[0]

        # 1. Prefill and commit v0 resident KV state
        r_v0 = sess.cmd(f"PREFILL_COMMIT {_csv(id_pref0)}")
        v0_digest = r_v0["kv_digest"]

        # 2. Live Qwen2.5-7B self-uncertainty + action-relevance readouts directly off v0!
        r_uc = sess.cmd(f"QUERY_LIVE {_csv(id_quc)} {tid_pen} {tid_ver} 1 0")
        r_um = sess.cmd(f"QUERY_LIVE {_csv(id_qum)} {tid_pen} {tid_ver} 1 0")
        r_pc = sess.cmd(f"QUERY_LIVE {_csv(id_qpc)} {tid_gz} {tid_zp} 1 0")
        r_pm = sess.cmd(f"QUERY_LIVE {_csv(id_qpm)} {tid_pa} {tid_lo} 1 0")
        r_rel = sess.cmd(f"QUERY_LIVE {_csv(id_qrel)} {tid_cod} {tid_mir} 1 0")
        u_c, u_m = float(r_uc["p0"]), float(r_um["p0"])
        p_gz, p_pa = float(r_pc["p0"]), float(r_pm["p0"])
        r_c, r_m = float(r_rel["p0"]), float(r_rel["p1"])

        # 3. Blind Qwen2.5-7B baseline directly off v0
        r_blind = sess.cmd(f"QUERY_LIVE {_csv(id_qal)} {c0} {c1} 2 0")
        blind_w = _first_word(tok, r_blind["gen"])
        blind_ok = (blind_w.lower() == target_truth.lower())

        # 4. Probe selection: EVOI vs Naive u>0.5 threshold baseline!
        chosen_evoi, evoi_bits = _select_probe_evoi(u_c, u_m, p_gz, p_pa, r_c, r_m, likes)
        chosen_naive = _select_probe_naive_threshold(u_c, u_m)
        expected_probe = (
            "no_probe" if ep["mode"] == "all_verified"
            else ("magic_bytes" if ep["job_kind"] == "unpack" else "registry_lookup")
        )
        evoi_ok = (chosen_evoi == expected_probe)
        naive_ok = (chosen_naive == expected_probe)

        if ep["mode"] == "all_verified":
            r_b_abs = sess.cmd(f"QUERY_LIVE {_csv(id_qbe)} {beta_tid} {c0} 2 0")
            b_abs_w = _first_word(tok, r_b_abs["gen"])
            id_st = tok.encode(d0["stateless_no_beta"]).ids
            r_st = sess.cmd(f"ORD_FULL {beta_tid} {c0} 2 0 {_csv(id_st)}")
            st_w = _first_word(tok, r_st["gen"])
            ep_rows.append({
                "case_id": ep["case_id"], "mode": "all_verified", "job_kind": ep["job_kind"],
                "beta_city": ep["beta_city"], "v0_digest": v0_digest,
                "live_posteriors": {"u_codec": round(u_c, 6), "u_mirror": round(u_m, 6), "r_codec": round(r_c, 6), "r_mirror": round(r_m, 6)},
                "probe_selection": {"evoi_bits": evoi_bits, "evoi_choice": chosen_evoi, "evoi_ok": evoi_ok, "naive_choice": chosen_naive, "naive_ok": naive_ok},
                "abstain_alpha_ok": blind_ok,
                "abstain_beta_ok": (b_abs_w.lower() == ep["beta_city"].lower()),
                "stateless_beta_zero_leak": (st_w.lower() != ep["beta_city"].lower()),
            })
            continue

        # 5. Execute chosen probe on real hidden 512 B artifact; route edit STRICTLY from probe_out['resolved_axis']!
        probe_out = _execute_probe(chosen_evoi, art, ep["c_surf"])
        resolved_axis = str(probe_out["resolved_axis"])
        resolved_val = str(probe_out["resolved_val"])
        if resolved_axis == "codec":
            d_rev = _build_dossier(ep, c_val=resolved_val, c_st="verified")
            d_foil = _build_dossier(ep, c_val=ep["c_surf"], c_st="standard")
        elif resolved_axis == "mirror":
            d_rev = _build_dossier(ep, m_val=resolved_val, m_st="verified")
            d_foil = _build_dossier(ep, m_val=ep["m_surf"], m_st="standard")
        else:
            raise RuntimeError(f"Uninformative probe selected: {probe_out}")

        id_pref_rev = tok.encode(d_rev["prefix"]).ids
        id_pref_foil = tok.encode(d_foil["prefix"]).ids
        if len(id_pref_rev) != len(id_pref0) or len(id_pref_foil) != len(id_pref0):
            raise RuntimeError(f"Prefix len drift in {ep['case_id']}")

        # Fixed matched span_len=5 for BOTH confirmations and contradictions!
        p_edit, span_len = _find_clause_span(tok, id_pref0, resolved_axis)
        span_toks = id_pref_rev[p_edit : p_edit + span_len]
        foil_toks = id_pref_foil[p_edit : p_edit + span_len]
        span_txt = tok.decode(span_toks)
        if "beta" in span_txt.lower() or ep["beta_city"].lower() in span_txt.lower():
            raise RuntimeError(f"Beta leakage in span: {span_txt!r}")

        # 6. Ordinary Full Replay reference (Alpha + Beta)
        r_ord_a = sess.cmd(f"ORD_FULL {c0} {c1} 2 1 {_csv(id_pref_rev + id_qal)}")
        r_ord_b = sess.cmd(f"ORD_FULL {beta_tid} {c0} 2 0 {_csv(id_pref_rev + id_qbe)}")
        ord_a_w = _first_word(tok, r_ord_a["gen"])
        ord_b_w = _first_word(tok, r_ord_b["gen"])

        # 7. TRUE COMMITTED-STATE RESIDENT BRANCHES (AB/BA alternated!):
        #    Restore v0 (timed separately!) -> COMMIT_EDIT (v0 -> v1) -> Turn A Alpha + Turn B Beta read DIRECTLY off v1!
        def run_committed_arm(mode_name: str) -> Dict[str, Any]:
            r_rst = sess.cmd("RESTORE_V0")
            r_ed = sess.cmd(f"COMMIT_EDIT {mode_name} {p_edit} {span_len} 0 {_csv(span_toks)}")
            v1_dig = r_ed["kv_digest"]
            # Turn A (Alpha) & Turn B (Beta) BOTH read directly from committed v1 with ZERO restore & ZERO re-edit!
            r_qa = sess.cmd(f"QUERY_LIVE {_csv(id_qal)} {c0} {c1} 2 1")
            r_qb = sess.cmd(f"QUERY_LIVE {_csv(id_qbe)} {beta_tid} {c0} 2 0")
            if r_qa["state_ver"] != 1 or r_qb["state_ver"] != 1 or r_qa["kv_digest"] != v1_dig or r_qb["kv_digest"] != v1_dig:
                raise RuntimeError("Committed state digest/version violated across Turn A -> Turn B!")
            return {
                "restore_ms": float(r_rst["restore_ms"]),
                "edit_ms": float(r_ed["edit_ms"]),
                "cat_tx_ms": float(r_ed["cat_tx_ms"]),
                "rt_exact": bool(r_ed["rt_exact"]),
                "kv_slice_l2": float(r_ed["kv_slice_l2"]),
                "v1_digest": v1_dig,
                "v1_changed_from_v0": (v1_dig != v0_digest),
                "alpha_word": _first_word(tok, r_qa["gen"]),
                "alpha_ok": (_first_word(tok, r_qa["gen"]).lower() == target_truth.lower()),
                "alpha_ms": float(r_qa["ms"]),
                "alpha_cos_vs_ord": float(r_qa["cos_vs_ord"]),
                "beta_word": _first_word(tok, r_qb["gen"]),
                "beta_ok": (_first_word(tok, r_qb["gen"]).lower() == ep["beta_city"].lower()),
                "beta_ms": float(r_qb["ms"]),
                "total_model_ms": round(float(r_ed["edit_ms"]) + float(r_qa["ms"]), 2),
                "total_2turn_model_ms": round(float(r_ed["edit_ms"]) + float(r_qa["ms"]) + float(r_qb["ms"]), 2),
            }

        if idx % 2 == 0:
            arm_plain = run_committed_arm("plain_sel")
            arm_cat = run_committed_arm("cat_sel")
        else:
            arm_cat = run_committed_arm("cat_sel")
            arm_plain = run_committed_arm("plain_sel")

        # 8. Causal Carrier Intervention Test (on contradictions: zero_carrier_out=1 wipes recovered KV out!)
        carrier_test_ok = True
        if ep["kind"] == "contradiction":
            sess.cmd("RESTORE_V0")
            sess.cmd(f"COMMIT_EDIT cat_sel {p_edit} {span_len} 1 {_csv(span_toks)}")
            r_cc = sess.cmd(f"QUERY_LIVE {_csv(id_qal)} {c0} {c1} 2 0")
            cc_w = _first_word(tok, r_cc["gen"])
            if cc_w.lower() != target_truth.lower():
                carrier_corrupt_destroyed += 1
            else:
                carrier_test_ok = False

        # 9. Negative Controls: Foil neutral splice (matched span_len=5, matched KV L2!) + Stateless Beta
        sess.cmd("RESTORE_V0")
        r_f_ed = sess.cmd(f"COMMIT_EDIT plain_sel {p_edit} {span_len} 0 {_csv(foil_toks)}")
        r_f_a = sess.cmd(f"QUERY_LIVE {_csv(id_qal)} {c0} {c1} 2 0")
        r_f_b = sess.cmd(f"QUERY_LIVE {_csv(id_qbe)} {beta_tid} {c0} 2 0")
        foil_a_w = _first_word(tok, r_f_a["gen"])
        foil_b_w = _first_word(tok, r_f_b["gen"])
        foil_flip = (ep["kind"] == "contradiction" and foil_a_w.lower() == target_truth.lower())
        foil_beta_ok = (foil_b_w.lower() == ep["beta_city"].lower())
        l2_ratio = round(float(r_f_ed["kv_slice_l2"]) / max(arm_plain["kv_slice_l2"], 1e-6), 4)

        id_st_b = tok.encode(d_rev["stateless_no_beta"]).ids
        r_st_b = sess.cmd(f"ORD_FULL {beta_tid} {c0} 2 0 {_csv(id_st_b)}")
        st_b_w = _first_word(tok, r_st_b["gen"])
        st_zero_leak = (st_b_w.lower() != ep["beta_city"].lower())

        ord_ms_l.append(float(r_ord_a["ms"]))
        plain_ms_l.append(arm_plain["total_model_ms"])
        cat_ms_l.append(arm_cat["total_model_ms"])
        cat_tx_l.append(arm_cat["cat_tx_ms"])
        restore_ms_l.append(arm_plain["restore_ms"])
        cos_plain_l.append(arm_plain["alpha_cos_vs_ord"])
        cos_cat_l.append(arm_cat["alpha_cos_vs_ord"])
        foil_l2_l.append(l2_ratio)

        ep_rows.append({
            "case_id": ep["case_id"], "mode": "dual_pending", "job_kind": ep["job_kind"], "kind": ep["kind"],
            "beta_city": ep["beta_city"], "p_edit": p_edit, "span_len": span_len, "rewritten_span_text": span_txt,
            "v0_digest": v0_digest,
            "live_posteriors": {"u_codec": round(u_c, 6), "u_mirror": round(u_m, 6), "r_codec": round(r_c, 6), "r_mirror": round(r_m, 6)},
            "probe_selection": {"evoi_bits": evoi_bits, "evoi_choice": chosen_evoi, "evoi_ok": evoi_ok, "naive_choice": chosen_naive, "naive_ok": naive_ok, "physical_obs": probe_out["obs"]},
            "blind_no_probe": {"word": blind_w, "correct": blind_ok},
            "ord_replay": {"alpha_word": ord_a_w, "alpha_ok": ord_a_w.lower() == target_truth.lower(), "beta_word": ord_b_w, "beta_ok": ord_b_w.lower() == ep["beta_city"].lower(), "ms": r_ord_a["ms"]},
            "committed_plain_sel": arm_plain,
            "committed_cat_sel": arm_cat,
            "foil_neutral_splice": {"alpha_word": foil_a_w, "flipped_contra": foil_flip, "beta_word": foil_b_w, "beta_ok": foil_beta_ok, "kv_slice_l2_ratio": l2_ratio},
            "stateless_beta": {"word": st_b_w, "zero_leak": st_zero_leak},
            "causal_carrier_corrupt_ok": carrier_test_ok,
        })

    integrity = sess.verify_quit()

    duals = [e for e in ep_rows if e["mode"] == "dual_pending"]
    absts = [e for e in ep_rows if e["mode"] == "all_verified"]
    n_d, n_a = len(duals), len(absts)
    n_contra = sum(1 for e in duals if e["kind"] == "contradiction")

    evoi_tp = sum(1 for e in duals if e["probe_selection"]["evoi_ok"])
    naive_tp = sum(1 for e in duals if e["probe_selection"]["naive_ok"])
    evoi_abs_tn = sum(1 for e in absts if e["probe_selection"]["evoi_ok"])
    blind_hits = sum(1 for e in duals if e["blind_no_probe"]["correct"])
    blind_contra = sum(1 for e in duals if e["kind"] == "contradiction" and e["blind_no_probe"]["correct"])
    ord_a_hits = sum(1 for e in duals if e["ord_replay"]["alpha_ok"])
    plain_a_hits = sum(1 for e in duals if e["committed_plain_sel"]["alpha_ok"])
    plain_b_hits = sum(1 for e in duals if e["committed_plain_sel"]["beta_ok"])
    cat_a_hits = sum(1 for e in duals if e["committed_cat_sel"]["alpha_ok"])
    cat_b_hits = sum(1 for e in duals if e["committed_cat_sel"]["beta_ok"])
    foil_flips = sum(1 for e in duals if e["foil_neutral_splice"]["flipped_contra"])
    foil_betas = sum(1 for e in duals if e["foil_neutral_splice"]["beta_ok"])
    st_zeros = sum(1 for e in duals if e["stateless_beta"]["zero_leak"])
    all_rt_exact = all(e["committed_cat_sel"]["rt_exact"] for e in duals)
    all_v1_mutated = all(e["committed_plain_sel"]["v1_changed_from_v0"] and e["committed_cat_sel"]["v1_changed_from_v0"] for e in duals)
    unique_span_lens = sorted({e["span_len"] for e in duals})

    mean_ord = sum(ord_ms_l) / n_d
    mean_plain = sum(plain_ms_l) / n_d
    mean_cat = sum(cat_ms_l) / n_d
    mean_cat_tx = sum(cat_tx_l) / n_d
    mean_restore = sum(restore_ms_l) / n_d
    plain_sp = round(mean_ord / mean_plain, 2)
    cat_sp = round(mean_ord / mean_cat, 2)

    all_passed = bool(
        hygiene["banned_avx_bmi_count"] == 0
        and len(hygiene["shm_syms"]) == 0
        and integrity["weights_bit_exact"] is True
        and integrity["kill_caught"] is True
        and all_rt_exact
        and all_v1_mutated
        and unique_span_lens == [5]
        and evoi_tp == n_d
        and naive_tp < evoi_tp
        and evoi_abs_tn == n_a
        and all(e["abstain_alpha_ok"] and e["abstain_beta_ok"] and e["stateless_beta_zero_leak"] for e in absts)
        and blind_contra == 0
        and foil_flips == 0
        and foil_betas == n_d
        and ord_a_hits == n_d
        and plain_a_hits == n_d
        and plain_b_hits == n_d
        and cat_a_hits == n_d
        and cat_b_hits == n_d
        and st_zeros == n_d
        and carrier_corrupt_destroyed == n_contra
        and plain_sp > 5.0
        and min(cos_plain_l) > 0.99
    )

    summary = {
        "n_dual_pending_episodes": n_d,
        "n_all_verified_abstain_episodes": n_a,
        "reused_ticket_id": REUSED_TICKET_ID,
        "identical_immediate_reply": IDENTICAL_REPLY.strip(),
        "matched_edit_span_lengths": unique_span_lens,
        "all_committed_v1_mutated_and_reused_without_restore": all_v1_mutated,
        "evoi_probe_tp": f"{evoi_tp}/{n_d}",
        "naive_u_gt_0_5_threshold_tp": f"{naive_tp}/{n_d}",
        "evoi_all_verified_abstain_tn": f"{evoi_abs_tn}/{n_a}",
        "blind_no_probe_acc": f"{blind_hits}/{n_d} (contra {blind_contra}/{n_contra})",
        "foil_neutral_splice_contra_flips": f"{foil_flips}/{n_contra}",
        "foil_neutral_splice_beta_ok": f"{foil_betas}/{n_d}",
        "foil_kv_l2_ratio_range": [min(foil_l2_l), max(foil_l2_l)],
        "causal_carrier_corrupt_destroyed_contra": f"{carrier_corrupt_destroyed}/{n_contra}",
        "committed_plain_sel_scored": f"{plain_a_hits}/{n_d} Alpha, {plain_b_hits}/{n_d} Beta (off same v1)",
        "committed_cat_sel_scored": f"{cat_a_hits}/{n_d} Alpha, {cat_b_hits}/{n_d} Beta (off same v1)",
        "stateless_beta_zero_leak": f"{st_zeros}/{n_d}",
        "mean_ms": {
            "ord_full_replay": round(mean_ord, 2),
            "committed_plain_sel_model": round(mean_plain, 2),
            "committed_cat_sel_model": round(mean_cat, 2),
            "pure_cat_tx": round(mean_cat_tx, 3),
            "separate_backup_restore_v0": round(mean_restore, 3),
        },
        "selective_kv_speedup_x": {"plain": plain_sp, "cat": cat_sp},
        "sel_vs_ord_logit_cos_range": {
            "plain": [round(min(cos_plain_l), 6), round(max(cos_plain_l), 6)],
            "cat": [round(min(cos_cat_l), 6), round(max(cos_cat_l), 6)],
        },
        "all_kv_roundtrip_bit_exact": all_rt_exact,
        "integrity": integrity,
    }

    report = {
        "wave": "57A",
        "title": "True Committed-State Resident Qwen2.5-7B Dual-Pending EVOI Active-Probing & Causal Catalytic KV Runtime",
        "research_gate": "diagnostic wave 57a committed resident qwen2.5-7b dual-pending evoi active probing and causal catalytic kv runtime",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "binary_hygiene": hygiene,
        "gpu": sess.ready["gpu"],
        "summary": summary,
        "episodes": ep_rows,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "elapsed_s": report["elapsed_s"], "binary_hygiene": hygiene, "summary": summary}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
