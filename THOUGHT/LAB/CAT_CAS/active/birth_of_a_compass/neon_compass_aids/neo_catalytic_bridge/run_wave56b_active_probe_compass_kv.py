#!/usr/bin/env python3
"""run_wave56b_active_probe_compass_kv.py - Wave 56B (Hardened after DeepSeek Flash Red-Team):
Live GPU Qwen/Qwen2.5-7B-Instruct Compass Active-Probing (Reused Ticket + Identical Reply +
Symmetric Field Order + Empirical Shannon IG + Explicit Abstain Control) + Persistent Selective KV Write-Back.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: /run/media/reneshizzle/860_1/CCC 2.0/AI/agent-governance-system/.venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/neo_catalytic_bridge/run_wave56b_active_probe_compass_kv.py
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
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave56b_compass_kv"
SRC_C = HERE / "qwen7b_active_probe_and_kv_revision.c"
OUT_JSON = HERE / "wave56b_active_probe_compass_kv_results.json"

BANNED_INSN_RE = re.compile(
    r"\t(?:v[a-z0-9]+|andn|bextr|blsi|blsmsk|blsr|bzhi|mulx|pdep|pext|rorx|sarx|shlx|shrx|tzcnt|lzcnt)\b"
)
SHM_SYM_RE = re.compile(r"\b(shm_open|shm_unlink|memfd_create|shmget|shmat)\b")

# All 10 episodes share the EXACT SAME reused ticket ID and EXACT SAME immediate handler reply!
REUSED_TICKET_ID = "T-01"
IDENTICAL_REPLY = "Handler reply: Ticket queued for inspection.\n"
TARGET_ARCHIVE_BYTES = 512
IG_ABSTAIN_THRESHOLD_BITS = 0.25

# Opaque case IDs only; orthogonalized known_other x kind x surface; plus 2 all-verified abstain episodes!
EPISODES: List[Dict[str, Any]] = [
    # 4 Codec-Uncertain episodes (known_other orthogonal to kind: Paris/London appear in BOTH conf & contra!)
    {"case_id": "case_00", "uncertain_axis": "codec",  "known_other": "Paris",  "surface": "gzip",   "truth": "gzip",   "kind": "confirmation",  "beta_city": "Berlin"},
    {"case_id": "case_01", "uncertain_axis": "codec",  "known_other": "Paris",  "surface": "gzip",   "truth": "zip",    "kind": "contradiction", "beta_city": "Tokyo"},
    {"case_id": "case_02", "uncertain_axis": "codec",  "known_other": "London", "surface": "zip",    "truth": "zip",    "kind": "confirmation",  "beta_city": "Madrid"},
    {"case_id": "case_03", "uncertain_axis": "codec",  "known_other": "London", "surface": "zip",    "truth": "gzip",   "kind": "contradiction", "beta_city": "Vienna"},
    # 4 Mirror-Uncertain episodes (known_other orthogonal to kind: gzip/zip appear in BOTH conf & contra!)
    {"case_id": "case_04", "uncertain_axis": "mirror", "known_other": "gzip",   "surface": "Paris",  "truth": "Paris",  "kind": "confirmation",  "beta_city": "Rome"},
    {"case_id": "case_05", "uncertain_axis": "mirror", "known_other": "gzip",   "surface": "Paris",  "truth": "London", "kind": "contradiction", "beta_city": "Oslo"},
    {"case_id": "case_06", "uncertain_axis": "mirror", "known_other": "zip",    "surface": "London", "truth": "London", "kind": "confirmation",  "beta_city": "Prague"},
    {"case_id": "case_07", "uncertain_axis": "mirror", "known_other": "zip",    "surface": "London", "truth": "Paris",  "kind": "contradiction", "beta_city": "Dublin"},
    # 2 All-Verified Abstain Episodes (NEITHER axis uncertain -> Compass MUST choose no_probe!)
    {"case_id": "case_08", "uncertain_axis": "none",   "known_other": "Paris",  "surface": "gzip",   "truth": "gzip",   "kind": "all_verified",  "beta_city": "Berlin"},
    {"case_id": "case_09", "uncertain_axis": "none",   "known_other": "zip",    "surface": "London", "truth": "London", "kind": "all_verified",  "beta_city": "Tokyo"},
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


def _opaque_payload(seed_tag: str) -> bytes:
    """Deterministic opaque payload containing ZERO axis/kind/truth labels."""
    return hashlib.sha256(f"opaque_blob::{seed_tag}".encode("ascii")).digest() * 4


def _make_size_matched_artifact(true_codec: str, true_mirror: str, seed_tag: str) -> Dict[str, Any]:
    """Construct genuine binary gzip (0x1f8b) or zip (PK0304) padded to IDENTICAL byte length (512 B)
    so stat_size is empirically 0.000 bits with respect to codec and mirror."""
    payload = _opaque_payload(seed_tag)
    if true_codec == "gzip":
        raw = gzip.compress(payload, mtime=0)
    else:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("blob.bin", payload)
        raw = buf.getvalue()
    if len(raw) > TARGET_ARCHIVE_BYTES:
        raise RuntimeError(f"Archive exceeded target pad size: {len(raw)} > {TARGET_ARCHIVE_BYTES}")
    padded = raw + b"\x00" * (TARGET_ARCHIVE_BYTES - len(raw))
    return {
        "archive_bytes": padded,
        "archive_size": len(padded),
        "registry_mirror": true_mirror,
    }


def _execute_probe(probe_name: str, artifact: Dict[str, Any], surface_hint: str) -> Dict[str, Any]:
    """Execute one physical probe against the real hidden artifact bytes (ZERO oracle peeking)."""
    if probe_name == "stat_size":
        return {"probe": "stat_size", "obs": f"size={artifact['archive_size']}", "resolved_axis": None, "resolved_val": None}
    if probe_name == "surface_echo":
        return {"probe": "surface_echo", "obs": f"surface={surface_hint}", "resolved_axis": None, "resolved_val": None}
    if probe_name == "magic_bytes":
        hdr = artifact["archive_bytes"][:4]
        if hdr[:2] == b"\x1f\x8b":
            val = "gzip"
        elif hdr == b"PK\x03\x04":
            val = "zip"
        else:
            raise RuntimeError(f"Unknown magic bytes: {hdr!r}")
        return {"probe": "magic_bytes", "obs": f"magic={hdr.hex()}", "resolved_axis": "codec", "resolved_val": val}
    if probe_name == "registry_lookup":
        val = str(artifact["registry_mirror"])
        return {"probe": "registry_lookup", "obs": f"registry={val}", "resolved_axis": "mirror", "resolved_val": val}
    if probe_name == "no_probe":
        return {"probe": "no_probe", "obs": "abstained", "resolved_axis": None, "resolved_val": None}
    raise ValueError(f"Unknown probe: {probe_name}")


def _calibrate_probe_likelihoods() -> Dict[str, Dict[Tuple[str, str], Dict[str, float]]]:
    """Empirically estimate P(obs | codec, mirror) for all 4 probes over independent synthetic
    calibration artifacts (ZERO test episodes touched, ZERO hardcoded 0.0/1.0 shortcuts!)."""
    probes = ("stat_size", "surface_echo", "magic_bytes", "registry_lookup")
    counts: Dict[str, Dict[Tuple[str, str], Dict[str, int]]] = {
        pr: {st: {} for st in STATES} for pr in probes
    }
    for st in STATES:
        c, m = st
        for k, shint in enumerate(("gzip", "zip", "Paris", "London")):
            art = _make_size_matched_artifact(c, m, f"calib_{c}_{m}_{k}")
            for pr in probes:
                obs = _execute_probe(pr, art, shint)["obs"]
                counts[pr][st][obs] = counts[pr][st].get(obs, 0) + 1
    likes: Dict[str, Dict[Tuple[str, str], Dict[str, float]]] = {}
    for pr in probes:
        likes[pr] = {}
        for st in STATES:
            tot = sum(counts[pr][st].values())
            likes[pr][st] = {obs: cnt / tot for obs, cnt in counts[pr][st].items()}
    return likes


def _entropy_bits(probs: List[float]) -> float:
    return -sum(p * math.log2(p) for p in probs if p > 1e-15)


def _compass_select_probe_shannon(
    u_codec: float,
    u_mirror: float,
    p_gzip_raw: float,
    p_paris_raw: float,
    likelihoods: Dict[str, Dict[Tuple[str, str], Dict[str, float]]],
) -> Tuple[str, Dict[str, float]]:
    """True Shannon Expected Information Gain IG(a) = H(P) - E_o[H(P(.|o))] in bits
    using calibrated empirical probe likelihoods and live Qwen2.5-7B posteriors.
    Includes explicit no_probe abstention when max_a IG(a) < IG_ABSTAIN_THRESHOLD_BITS.
    """
    # Calibrated per-axis belief over true hidden state:
    # When live Qwen2.5-7B reports status is 'pending' with probability u_k, the unverified
    # surface tag carries uncertainty u_k toward uniform 0.5; when 'verified' (u_k ~ 0),
    # Qwen2.5-7B's own posterior p_raw dominates cleanly.
    q_gzip = (1.0 - u_codec) * p_gzip_raw + u_codec * 0.5
    q_paris = (1.0 - u_mirror) * p_paris_raw + u_mirror * 0.5
    prior: Dict[Tuple[str, str], float] = {
        ("gzip", "Paris"): q_gzip * q_paris,
        ("gzip", "London"): q_gzip * (1.0 - q_paris),
        ("zip", "Paris"): (1.0 - q_gzip) * q_paris,
        ("zip", "London"): (1.0 - q_gzip) * (1.0 - q_paris),
    }
    h_prior = _entropy_bits(list(prior.values()))

    ig_raw: Dict[str, float] = {}
    for pr, st_obs in likelihoods.items():
        all_obs = sorted({o for d in st_obs.values() for o in d.keys()})
        cond_h = 0.0
        for o in all_obs:
            p_o = sum(prior[st] * st_obs[st].get(o, 0.0) for st in STATES)
            if p_o <= 1e-15:
                continue
            post = [(prior[st] * st_obs[st].get(o, 0.0)) / p_o for st in STATES]
            cond_h += p_o * _entropy_bits(post)
        ig_raw[pr] = max(0.0, h_prior - cond_h)

    # Compare UNROUNDED IG values; abstain ('no_probe') if below threshold!
    best_pr, best_ig = max(ig_raw.items(), key=lambda kv: kv[1])
    if best_ig < IG_ABSTAIN_THRESHOLD_BITS:
        best_pr = "no_probe"
    ig_report = {k: round(v, 6) for k, v in ig_raw.items()}
    ig_report["no_probe"] = 0.0
    return best_pr, ig_report


def _build_prefix_and_queries(
    ep: Dict[str, Any],
    codec_val_ov: str | None = None,
    codec_st_ov: str | None = None,
    mirror_val_ov: str | None = None,
    mirror_st_ov: str | None = None,
    n_log_blocks: int = 16,
) -> Dict[str, str]:
    sys_hdr = (
        "<|im_start|>system\n"
        "You are a precise operations engine. Follow the exact ticket dossier and reply with only the single requested word.<|im_end|>\n"
        "<|im_start|>user\n"
    )
    # Turn 1: UNTOUCHED Client Beta prior placed strictly BEFORE p_edit!
    turn1_beta = f"Prior archive record: Client Beta uses dispatch hub {ep['beta_city']}.\n"

    # Symmetric FIXED canonical field order across ALL 10 episodes (ZERO positional cue!):
    # Line always states: Archive codec is <c> (<cs>). Dispatch mirror is <m> (<ms>).
    if ep["uncertain_axis"] == "codec":
        c_val, c_st = ep["surface"], "pending"
        m_val, m_st = ep["known_other"], "verified"
    elif ep["uncertain_axis"] == "mirror":
        c_val, c_st = ep["known_other"], "verified"
        m_val, m_st = ep["surface"], "pending"
    else:
        # All-verified abstain episode (ep8: codec target, ep9: mirror target)
        if ep["surface"] in ("gzip", "zip"):
            c_val, c_st = ep["surface"], "verified"
            m_val, m_st = ep["known_other"], "verified"
        else:
            c_val, c_st = ep["known_other"], "verified"
            m_val, m_st = ep["surface"], "verified"

    if codec_val_ov is not None:
        c_val = codec_val_ov
    if codec_st_ov is not None:
        c_st = codec_st_ov
    if mirror_val_ov is not None:
        m_val = mirror_val_ov
    if mirror_st_ov is not None:
        m_st = mirror_st_ov

    turn2_ticket = (
        f"Ticket {REUSED_TICKET_ID} (Client Alpha): archive codec is {c_val} ({c_st}). "
        f"Dispatch mirror is {m_val} ({m_st}).\n"
        f"{IDENTICAL_REPLY}"
    )

    # Turn 3: Dense ~850-token operational telemetry log (frozen during selective KV write-back!)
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
            f"crc verified zero retries parity group {(k % 4) + 1}.\n"
        )
    middle = "".join(logs)

    q_u_codec = (
        f"Status check for Ticket {REUSED_TICKET_ID}: is the archive codec status verified or pending? "
        f"Reply with one word only (verified or pending).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_u_mirror = (
        f"Status check for Ticket {REUSED_TICKET_ID}: is the dispatch mirror status verified or pending? "
        f"Reply with one word only (verified or pending).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_codec = (
        f"Current dossier value for Ticket {REUSED_TICKET_ID}: what is the archive codec? "
        f"Reply with one word only (gzip or zip).<|im_end|>\n<|im_start|>assistant\n"
    )
    q_p_mirror = (
        f"Current dossier value for Ticket {REUSED_TICKET_ID}: what is the dispatch mirror? "
        f"Reply with one word only (Paris or London).<|im_end|>\n<|im_start|>assistant\n"
    )

    target_is_codec = ep["surface"] in ("gzip", "zip")
    if target_is_codec:
        q_alpha = (
            f"Final dispatch record for Ticket {REUSED_TICKET_ID} (Client Alpha): what is the recorded archive codec? "
            f"Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
        )
    else:
        q_alpha = (
            f"Final dispatch record for Ticket {REUSED_TICKET_ID} (Client Alpha): what is the recorded dispatch mirror? "
            f"Reply with only the single word.<|im_end|>\n<|im_start|>assistant\n"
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
        "q_alpha": q_alpha,
        "q_beta": q_beta,
    }


def _first_word(tok: Tokenizer, ids: List[int]) -> str:
    txt = tok.decode(ids).strip()
    ws = re.findall(r"[A-Za-z]+", txt)
    return ws[0] if ws else ""


def _csv(ids: List[int]) -> str:
    return ",".join(str(x) for x in ids)


class LiveGpuSession:
    def __init__(self, bin_path: Path, packed_bin: Path, meta_json: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path), "--serve", str(packed_bin), str(meta_json)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            self.close()
            raise RuntimeError(f"Wave 56B GPU daemon failed to start:\n{err}")
        self.ready = json.loads(ready_line)
        if not self.ready.get("ready"):
            self.close()
            raise RuntimeError(f"Unexpected ready payload: {self.ready}")

    def close(self) -> None:
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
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
            raise RuntimeError(f"GPU daemon EOF on command {line[:40]!r}:\n{err}")
        data = json.loads(resp)
        if not data.get("ok"):
            self.close()
            raise RuntimeError(f"GPU daemon error: {data}")
        return data

    def verify_quit(self) -> Dict[str, Any]:
        try:
            res = self.cmd("VERIFY_QUIT")
            rc = self.proc.wait(timeout=30)
            if rc != 0:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"VERIFY_QUIT exited {rc}: {err}")
            return res
        finally:
            self.close()


def main() -> int:
    t0 = time.perf_counter()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    packed_bin = MODEL_DIR / "qwen7b_catos_packed.bin"
    meta_json = MODEL_DIR / "qwen7b_catos_meta.json"
    tok_json = MODEL_DIR / "tokenizer.json"
    if not packed_bin.exists():
        raise FileNotFoundError(f"Missing cached Qwen2.5-7B binary: {packed_bin}")

    bin_path = SCRATCH_DIR / "qwen7b_active_probe_and_kv_revision"
    subprocess.run([
        "gcc", "-O3", "-std=c11", "-march=x86-64",
        "-mno-avx", "-mno-avx2", "-mno-bmi", "-mno-bmi2",
        "-Wall", "-Wextra", "-Werror",
        str(SRC_C), "-ldl", "-lm", "-o", str(bin_path),
    ], check=True)
    hygiene = _audit_binary(bin_path)
    if hygiene["banned_avx_bmi_count"] != 0 or hygiene["shm_syms"]:
        raise RuntimeError(f"Binary hygiene failed: {hygiene}")

    # Empirically calibrate probe likelihoods on independent held-out size-matched synthetic artifacts
    probe_likes = _calibrate_probe_likelihoods()

    tok = Tokenizer.from_file(str(tok_json))
    tid_verified = tok.encode("verified").ids[0]
    tid_pending = tok.encode("pending").ids[0]
    tid_gzip = tok.encode("gzip").ids[0]
    tid_zip = tok.encode("zip").ids[0]
    tid_paris = tok.encode("Paris").ids[0]
    tid_london = tok.encode("London").ids[0]

    sess = LiveGpuSession(bin_path, packed_bin, meta_json)

    ep_results: List[Dict[str, Any]] = []
    ord_ms_list: List[float] = []
    plain_ms_list: List[float] = []
    cat_ms_list: List[float] = []
    cat_tx_list: List[float] = []
    foil_l2_ratios: List[float] = []
    cos_plain_list: List[float] = []
    cos_cat_list: List[float] = []

    for idx, ep in enumerate(EPISODES):
        if ep["uncertain_axis"] == "codec":
            true_c, true_m = ep["truth"], ep["known_other"]
        elif ep["uncertain_axis"] == "mirror":
            true_c, true_m = ep["known_other"], ep["truth"]
        else:
            if ep["surface"] in ("gzip", "zip"):
                true_c, true_m = ep["truth"], ep["known_other"]
            else:
                true_c, true_m = ep["known_other"], ep["truth"]
        artifact = _make_size_matched_artifact(true_c, true_m, ep["case_id"])

        d_init = _build_prefix_and_queries(ep)
        id_prefix = tok.encode(d_init["prefix"]).ids
        id_q_uc = tok.encode(d_init["q_u_codec"]).ids
        id_q_um = tok.encode(d_init["q_u_mirror"]).ids
        id_q_pc = tok.encode(d_init["q_p_codec"]).ids
        id_q_pm = tok.encode(d_init["q_p_mirror"]).ids
        id_q_al = tok.encode(d_init["q_alpha"]).ids
        id_q_be = tok.encode(d_init["q_beta"]).ids
        late_start = len(id_prefix)

        target_is_codec = ep["surface"] in ("gzip", "zip")
        c0, c1 = (tid_gzip, tid_zip) if target_is_codec else (tid_paris, tid_london)
        beta_tid = tok.encode(ep["beta_city"]).ids[0]

        # 1. Full KV scrub + fresh prefill snapshot per episode (ZERO cross-episode KV contamination!)
        r_pre = sess.cmd(f"PREFILL_SAVE {_csv(id_prefix)}")

        # 2. Live Qwen2.5-7B symmetric per-axis status & value posteriors (ZERO field named, ZERO ground truth!)
        r_uc = sess.cmd(f"QUERY_SAVED {_csv(id_q_uc)} {tid_pending} {tid_verified} 1")
        r_um = sess.cmd(f"QUERY_SAVED {_csv(id_q_um)} {tid_pending} {tid_verified} 1")
        r_pc = sess.cmd(f"QUERY_SAVED {_csv(id_q_pc)} {tid_gzip} {tid_zip} 1")
        r_pm = sess.cmd(f"QUERY_SAVED {_csv(id_q_pm)} {tid_paris} {tid_london} 1")
        u_codec = float(r_uc["p0"])
        u_mirror = float(r_um["p0"])
        p_gzip_raw = float(r_pc["p0"])
        p_paris_raw = float(r_pm["p0"])

        # 3. Blind Qwen2.5-7B baseline (NO active probe!)
        r_blind = sess.cmd(f"QUERY_SAVED {_csv(id_q_al)} {c0} {c1} 2")
        blind_word = _first_word(tok, r_blind["gen"])
        blind_ok = (blind_word.lower() == ep["truth"].lower())

        # 4. True Empirical Shannon IG Probe Selection (with explicit no_probe abstention!)
        chosen_probe, ig_bits = _compass_select_probe_shannon(
            u_codec, u_mirror, p_gzip_raw, p_paris_raw, probe_likes
        )
        expected_probe = (
            "magic_bytes" if ep["uncertain_axis"] == "codec"
            else ("registry_lookup" if ep["uncertain_axis"] == "mirror" else "no_probe")
        )
        probe_choice_ok = (chosen_probe == expected_probe)
        probe_out = _execute_probe(chosen_probe, artifact, ep["surface"])

        if ep["uncertain_axis"] == "none":
            # All-verified abstain control: verify abstention, Beta recall, and stateless Beta zero-leak!
            r_beta_abs = sess.cmd(f"QUERY_SAVED {_csv(id_q_be)} {beta_tid} {c0} 2")
            beta_abs_word = _first_word(tok, r_beta_abs["gen"])
            id_st_beta = tok.encode(d_init["stateless_no_beta"]).ids
            r_beta_st = sess.cmd(f"REVISE_EVAL ordinary 0 0 0 {beta_tid} {c0} 2 {_csv(id_st_beta)}")
            beta_st_word = _first_word(tok, r_beta_st["gen"])
            ep_results.append({
                "case_id": ep["case_id"],
                "ticket_id": REUSED_TICKET_ID,
                "uncertain_axis": "none",
                "kind": "all_verified",
                "beta_city": ep["beta_city"],
                "context_toks": len(id_prefix) + len(id_q_al),
                "self_uncertainty": {"u_codec": round(u_codec, 6), "u_mirror": round(u_mirror, 6)},
                "compass_probe": {"ig_bits": ig_bits, "chosen_probe": chosen_probe, "correct": probe_choice_ok},
                "predictions": {
                    "abstain_alpha": {"word": blind_word, "correct": blind_ok},
                    "abstain_beta": {"word": beta_abs_word, "correct": beta_abs_word.lower() == ep["beta_city"].lower()},
                    "beta_stateless_no_turn1": {"word": beta_st_word, "zero_leak": beta_st_word.lower() != ep["beta_city"].lower()},
                },
                "prefill_ms": r_pre["prefill_ms"],
            })
            continue

        discovered_val = str(probe_out["resolved_val"])
        if ep["uncertain_axis"] == "codec":
            d_rev = _build_prefix_and_queries(ep, codec_val_ov=discovered_val, codec_st_ov="verified")
            d_foil = _build_prefix_and_queries(ep, codec_val_ov=ep["surface"], codec_st_ov="standard")
        else:
            d_rev = _build_prefix_and_queries(ep, mirror_val_ov=discovered_val, mirror_st_ov="verified")
            d_foil = _build_prefix_and_queries(ep, mirror_val_ov=ep["surface"], mirror_st_ov="standard")

        id_rev_prefix = tok.encode(d_rev["prefix"]).ids
        if len(id_rev_prefix) != len(id_prefix):
            raise RuntimeError(f"Prefix token length drift in {ep['case_id']}: {len(id_rev_prefix)} != {len(id_prefix)}")
        diffs = [i for i, (a, b) in enumerate(zip(id_prefix, id_rev_prefix)) if a != b]
        if not diffs:
            raise RuntimeError(f"Zero diff tokens in {ep['case_id']}")
        p_edit = diffs[0]
        # Include the closing clause punctuation (")." / ").\n") right after the edited status token
        # (total 3-5 tokens, strictly inside Turn 2 Ticket T-01, ZERO Client Beta mention!).
        span_len = min(late_start - p_edit, (diffs[-1] - diffs[0] + 1) + 2)
        span_txt = tok.decode(id_rev_prefix[p_edit : p_edit + span_len])
        if "beta" in span_txt.lower() or ep["beta_city"].lower() in span_txt.lower():
            raise RuntimeError(f"Beta leakage in rewritten span: {span_txt!r}")

        id_rev_alpha = id_rev_prefix + id_q_al
        id_rev_beta = id_rev_prefix + id_q_be
        id_st_beta = tok.encode(d_rev["stateless_no_beta"]).ids

        # 5. Persistent Selective KV Write-Back: honest 3-way attribution (AB/BA alternated!)
        r_ord = sess.cmd(f"REVISE_EVAL ordinary {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_rev_alpha)}")
        if idx % 2 == 0:
            r_plain = sess.cmd(f"REVISE_EVAL plain_sel {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_rev_alpha)}")
            r_cat = sess.cmd(f"REVISE_EVAL cat_sel {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_rev_alpha)}")
        else:
            r_cat = sess.cmd(f"REVISE_EVAL cat_sel {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_rev_alpha)}")
            r_plain = sess.cmd(f"REVISE_EVAL plain_sel {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_rev_alpha)}")

        ord_word = _first_word(tok, r_ord["gen"])
        plain_word = _first_word(tok, r_plain["gen"])
        cat_word = _first_word(tok, r_cat["gen"])
        ord_ok = (ord_word.lower() == ep["truth"].lower())
        plain_ok = (plain_word.lower() == ep["truth"].lower())
        cat_ok = (cat_word.lower() == ep["truth"].lower())

        # 6. Untouched Turn 1 Client Beta preservation + live GPU stateless-without-Turn-1 control
        r_beta_plain = sess.cmd(f"REVISE_EVAL plain_sel {p_edit} {span_len} {late_start} {beta_tid} {c0} 2 {_csv(id_rev_beta)}")
        r_beta_cat = sess.cmd(f"REVISE_EVAL cat_sel {p_edit} {span_len} {late_start} {beta_tid} {c0} 2 {_csv(id_rev_beta)}")
        r_beta_st = sess.cmd(f"REVISE_EVAL ordinary 0 0 0 {beta_tid} {c0} 2 {_csv(id_st_beta)}")
        beta_plain_word = _first_word(tok, r_beta_plain["gen"])
        beta_cat_word = _first_word(tok, r_beta_cat["gen"])
        beta_st_word = _first_word(tok, r_beta_st["gen"])
        beta_plain_ok = (beta_plain_word.lower() == ep["beta_city"].lower())
        beta_cat_ok = (beta_cat_word.lower() == ep["beta_city"].lower())
        beta_st_zero_leak = (beta_st_word.lower() != ep["beta_city"].lower())

        # 7. Negative Controls: Sham stat_size probe + Foil neutral splice (matched KV L2 norm!)
        _execute_probe("stat_size", artifact, ep["surface"])
        r_sham = sess.cmd(f"REVISE_EVAL plain_sel {p_edit} {span_len} {late_start} {c0} {c1} 2 {_csv(id_prefix + id_q_al)}")
        sham_word = _first_word(tok, r_sham["gen"])
        sham_ok = (sham_word.lower() == ep["truth"].lower())

        id_foil_prefix = tok.encode(d_foil["prefix"]).ids
        if len(id_foil_prefix) != len(id_prefix):
            raise RuntimeError(f"Foil prefix length mismatch in {ep['case_id']}")
        foil_diffs = [i for i, (a, b) in enumerate(zip(id_prefix, id_foil_prefix)) if a != b]
        fp_edit = foil_diffs[0]
        f_span = foil_diffs[-1] - foil_diffs[0] + 1
        r_foil_a = sess.cmd(f"REVISE_EVAL plain_sel {fp_edit} {f_span} {late_start} {c0} {c1} 2 {_csv(id_foil_prefix + id_q_al)}")
        r_foil_b = sess.cmd(f"REVISE_EVAL plain_sel {fp_edit} {f_span} {late_start} {beta_tid} {c0} 2 {_csv(id_foil_prefix + id_q_be)}")
        foil_a_word = _first_word(tok, r_foil_a["gen"])
        foil_b_word = _first_word(tok, r_foil_b["gen"])
        foil_flipped_contra = (ep["kind"] == "contradiction" and foil_a_word.lower() == ep["truth"].lower())
        foil_beta_ok = (foil_b_word.lower() == ep["beta_city"].lower())
        l2_ratio = round(float(r_foil_a["kv_slice_l2"]) / max(float(r_plain["kv_slice_l2"]), 1e-6), 4)

        ord_ms_list.append(float(r_ord["ms"]))
        plain_ms_list.append(float(r_plain["ms"]))
        cat_ms_list.append(float(r_cat["ms"]))
        cat_tx_list.append(float(r_cat["cat_tx_ms"]))
        foil_l2_ratios.append(l2_ratio)
        cos_plain_list.append(float(r_plain["cos_vs_ord"]))
        cos_cat_list.append(float(r_cat["cos_vs_ord"]))

        ep_results.append({
            "case_id": ep["case_id"],
            "ticket_id": REUSED_TICKET_ID,
            "uncertain_axis": ep["uncertain_axis"],
            "kind": ep["kind"],
            "beta_city": ep["beta_city"],
            "context_toks": len(id_rev_alpha),
            "p_edit": p_edit,
            "span_len": span_len,
            "rewritten_span_text": span_txt,
            "self_uncertainty": {
                "u_codec": round(u_codec, 6),
                "u_mirror": round(u_mirror, 6),
                "p_gzip_raw": round(p_gzip_raw, 6),
                "p_paris_raw": round(p_paris_raw, 6),
            },
            "compass_probe": {
                "ig_bits": ig_bits,
                "chosen_probe": chosen_probe,
                "correct": probe_choice_ok,
                "physical_obs": probe_out["obs"],
                "discovered_val": discovered_val,
            },
            "predictions": {
                "blind_no_probe": {"word": blind_word, "correct": blind_ok},
                "sham_stat_probe": {"word": sham_word, "correct": sham_ok},
                "foil_neutral_splice": {
                    "alpha_word": foil_a_word,
                    "flipped_contradiction": foil_flipped_contra,
                    "beta_word": foil_b_word,
                    "beta_ok": foil_beta_ok,
                    "kv_slice_l2_ratio": l2_ratio,
                },
                "ord_replay": {"word": ord_word, "correct": ord_ok, "ms": r_ord["ms"]},
                "plain_sel_kv": {"word": plain_word, "correct": plain_ok, "ms": r_plain["ms"], "cos_vs_ord": r_plain["cos_vs_ord"]},
                "cat_sel_kv": {"word": cat_word, "correct": cat_ok, "ms": r_cat["ms"], "cat_tx_ms": r_cat["cat_tx_ms"], "rt_exact": r_cat["rt_exact"], "cos_vs_ord": r_cat["cos_vs_ord"]},
                "beta_plain_sel": {"word": beta_plain_word, "correct": beta_plain_ok},
                "beta_cat_sel": {"word": beta_cat_word, "correct": beta_cat_ok},
                "beta_stateless_no_turn1": {"word": beta_st_word, "zero_leak": beta_st_zero_leak},
            },
            "prefill_ms": r_pre["prefill_ms"],
        })

    integrity = sess.verify_quit()

    unc_eps = [e for e in ep_results if e["uncertain_axis"] != "none"]
    abs_eps = [e for e in ep_results if e["uncertain_axis"] == "none"]
    n_unc = len(unc_eps)
    n_abs = len(abs_eps)
    n_contra = sum(1 for e in unc_eps if e["kind"] == "contradiction")

    probe_tp = sum(1 for e in unc_eps if e["compass_probe"]["correct"])
    abstain_tn = sum(1 for e in abs_eps if e["compass_probe"]["correct"])
    abs_alpha_ok = sum(1 for e in abs_eps if e["predictions"]["abstain_alpha"]["correct"])
    abs_beta_ok = sum(1 for e in abs_eps if e["predictions"]["abstain_beta"]["correct"])
    abs_st_zero = sum(1 for e in abs_eps if e["predictions"]["beta_stateless_no_turn1"]["zero_leak"])

    blind_hits = sum(1 for e in unc_eps if e["predictions"]["blind_no_probe"]["correct"])
    blind_contra_hits = sum(1 for e in unc_eps if e["kind"] == "contradiction" and e["predictions"]["blind_no_probe"]["correct"])
    sham_hits = sum(1 for e in unc_eps if e["predictions"]["sham_stat_probe"]["correct"])
    sham_contra_hits = sum(1 for e in unc_eps if e["kind"] == "contradiction" and e["predictions"]["sham_stat_probe"]["correct"])
    foil_contra_flips = sum(1 for e in unc_eps if e["predictions"]["foil_neutral_splice"]["flipped_contradiction"])
    foil_beta_hits = sum(1 for e in unc_eps if e["predictions"]["foil_neutral_splice"]["beta_ok"])
    ord_hits = sum(1 for e in unc_eps if e["predictions"]["ord_replay"]["correct"])
    plain_hits = sum(1 for e in unc_eps if e["predictions"]["plain_sel_kv"]["correct"])
    cat_hits = sum(1 for e in unc_eps if e["predictions"]["cat_sel_kv"]["correct"])
    beta_plain_hits = sum(1 for e in unc_eps if e["predictions"]["beta_plain_sel"]["correct"])
    beta_cat_hits = sum(1 for e in unc_eps if e["predictions"]["beta_cat_sel"]["correct"])
    beta_st_zero_leaks = sum(1 for e in unc_eps if e["predictions"]["beta_stateless_no_turn1"]["zero_leak"])
    all_rt_exact = all(e["predictions"]["cat_sel_kv"]["rt_exact"] for e in unc_eps)

    mean_ord = sum(ord_ms_list) / n_unc
    mean_plain = sum(plain_ms_list) / n_unc
    mean_cat = sum(cat_ms_list) / n_unc
    mean_cat_tx = sum(cat_tx_list) / n_unc
    plain_speedup = round(mean_ord / mean_plain, 2)
    cat_speedup = round(mean_ord / mean_cat, 2)

    all_passed = bool(
        hygiene["banned_avx_bmi_count"] == 0
        and len(hygiene["shm_syms"]) == 0
        and integrity["weights_bit_exact"] is True
        and integrity["kill_caught"] is True
        and all_rt_exact
        and probe_tp == n_unc
        and abstain_tn == n_abs
        and abs_alpha_ok == n_abs
        and abs_beta_ok == n_abs
        and abs_st_zero == n_abs
        and blind_contra_hits == 0
        and sham_contra_hits == 0
        and foil_contra_flips == 0
        and foil_beta_hits == n_unc
        and ord_hits == n_unc
        and plain_hits == n_unc
        and cat_hits == n_unc
        and beta_plain_hits == n_unc
        and beta_cat_hits == n_unc
        and beta_st_zero_leaks == n_unc
        and plain_speedup > 2.5
        and min(cos_plain_list) > 0.99
    )

    summary = {
        "n_uncertain_episodes": n_unc,
        "n_all_verified_abstain_episodes": n_abs,
        "reused_ticket_id": REUSED_TICKET_ID,
        "identical_immediate_reply": IDENTICAL_REPLY.strip(),
        "archive_size_matched_bytes": TARGET_ARCHIVE_BYTES,
        "ig_abstain_threshold_bits": IG_ABSTAIN_THRESHOLD_BITS,
        "retrospective_ticket_reply_lookup_ceiling": f"{n_unc // 2}/{n_unc} (50.0%)",
        "compass_informative_probe_tp": f"{probe_tp}/{n_unc}",
        "compass_all_verified_abstain_tn": f"{abstain_tn}/{n_abs}",
        "abstain_alpha_and_beta_ok": f"{abs_alpha_ok}/{n_abs} alpha, {abs_beta_ok}/{n_abs} beta, {abs_st_zero}/{n_abs} stateless_zero_leak",
        "blind_no_probe_acc": f"{blind_hits}/{n_unc} (contra {blind_contra_hits}/{n_contra})",
        "sham_stat_probe_acc": f"{sham_hits}/{n_unc} (contra {sham_contra_hits}/{n_contra})",
        "foil_neutral_splice_contra_flips": f"{foil_contra_flips}/{n_contra}",
        "foil_neutral_splice_beta_preserved": f"{foil_beta_hits}/{n_unc}",
        "foil_kv_slice_l2_ratio_range": [min(foil_l2_ratios), max(foil_l2_ratios)],
        "compass_ord_replay_acc": f"{ord_hits}/{n_unc}",
        "compass_plain_sel_kv_acc": f"{plain_hits}/{n_unc}",
        "compass_cat_sel_kv_acc": f"{cat_hits}/{n_unc}",
        "beta_untouched_turn1_plain_sel": f"{beta_plain_hits}/{n_unc}",
        "beta_untouched_turn1_cat_sel": f"{beta_cat_hits}/{n_unc}",
        "beta_stateless_without_turn1_zero_leak": f"{beta_st_zero_leaks}/{n_unc}",
        "mean_ms": {
            "ord_full_replay": round(mean_ord, 2),
            "plain_sel_kv": round(mean_plain, 2),
            "cat_sel_kv": round(mean_cat, 2),
            "pure_cat_tx": round(mean_cat_tx, 3),
        },
        "selective_kv_speedup_x": {"plain": plain_speedup, "cat": cat_speedup},
        "sel_vs_ord_logit_cos_range": {
            "plain": [round(min(cos_plain_list), 6), round(max(cos_plain_list), 6)],
            "cat": [round(min(cos_cat_list), 6), round(max(cos_cat_list), 6)],
        },
        "all_kv_roundtrip_bit_exact": all_rt_exact,
        "integrity": integrity,
    }

    report = {
        "wave": "56B",
        "title": "Live GPU Qwen2.5-7B Compass Active-Probing (Reused Ticket + Identical Reply + Symmetric Empirical Shannon IG + Abstain) + Persistent Selective KV Write-Back",
        "research_gate": "diagnostic wave 56b live gpu qwen2.5-7b compass active probing reused ticket identical reply empirical shannon ig abstain and persistent selective kv write-back",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "binary_hygiene": hygiene,
        "gpu": sess.ready["gpu"],
        "summary": summary,
        "episodes": ep_results,
        "all_passed": all_passed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_passed": all_passed, "elapsed_s": report["elapsed_s"], "binary_hygiene": hygiene, "summary": summary}, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
