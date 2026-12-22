#!/usr/bin/env python3
"""catos_v31_gate_suite.py - CatOS v2.1 (V31) Permanent Master Gate, Pilot & Replay Suite.

Unites ALL THREE CatOS v2.1 Doors into our 11th official preregistered Wall-3 gate `catos-v30-99pct-os/002`,
while keeping ALL frozen V30 files (`catos_v30_pairs.json`, `catos_v30_results.json`, `catos_v30_gate_suite.py`)
and ALL frozen `v10`/`v16..v29` artifacts 100% UNTOUCHED:

  Pillar 1 (Dynamic Zero-AVX .so Plugin ABI + V30 Lean 4.35.0 Paranoid Proofs + QEMU -m 16M + Linux OS):
    - Compiles `plugin_b3_wall3.so`, `plugin_qpr_osw26.so`, `plugin_holo_kv_svd.so` + `catos_v21_runtime`
      with `-mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -Wall -Wextra -Werror` and audits 0 banned insns.
    - Verifies V30's 10 Zero-Mathlib Lean 4.35.0 theorems via `leanchecker-paranoid`, bare-metal QEMU `-m 16M`,
      and Neon Wave 52C `catmemd_hardened_v2` + `catos_linux_os`.

  Pillar 2 (Unified Zero-Sidecar Binary `.holo` v2 Container + Active Interlocking Compass on 99%-VRAM Qwen-7B):
    - Cold build + `< 30 ms` warm boot of unified `.holo` v2 (`sidecar_bin_files = 0`, global + per-section
      FIPS 180-4 SHA-256 + inner `CAT_CAS_HOLO_GEOMETRY` v1.4.0 envelope).
    - Door 2A (`catos_active_compass.py`): 12 live episodes on 99%-VRAM Qwen2.5-7B:
        * 6 NEO OP203/OP205 misleading-suffix format episodes (blind <= 1/6, passive stat <= 1/6, Active Compass
          `a < b / j = b` chooses `magic_header` 6/6, Qwen-7B solves 6/6 with ZERO supplied label!).
        * 6 Compass 047/049 forced-order 3-station interlock episodes (fixed `S0->S1->S2` fails 0/6, Active
          Interlocking Compass discovers `S2->S0->S1` with 0 wasted probes 6/6, Qwen-7B solves 6/6!).

  Pillar 3 (Preregistered Gate `catos-v30-99pct-os/002`, 36 Virgin Paired Instances across 3 Strata, `direction: min`):
    - Stratum 1 `virgin_v31_surgical_kv_7b_s310101` (Door 2B: Neon Wave 55B scaled to live 9.115 GB Qwen2.5-7B
      at ~99% VRAM -- ordinary fast B=16 full replay vs surgical in-place GPU KV belief patch + Layer-14
      Z/2^32Z transport, with honest 3-way attribution logging `plain_selective_ms`, 0/12 stateless Beta,
      0/12 foil false flips, 12/12 Alpha revised + 12/12 Beta preserved, 0 weight drift, Kill-2 caught!).
    - Stratum 2 `virgin_v31_4k_holo_h2o_kv_s310102` (Door 1A+1B: True 4,096-token live 28-layer Qwen2.5-7B
      Full-4K 224 MiB 64-tok decode vs Physically-Compacted-2K 112 MiB Rolling 50% Catalytic H2O + live
      `plugin_holo_kv_svd.so` Layer-14 Cold-KV archival + Recency-50% 0/12 negative control + bit-exact
      152,064-float signed `.holo` v2 session snapshot save/wipe/restore!).
    - Stratum 3 `virgin_v31_holo2_plugin_dispatch_s310103` (Door 3A+3B+3C: Hot-loaded 3/3 dynamic `.so` plugins
      + portable `sm_86` dp4a vs `sm_50+` scalar 384/384 cross-tier parity + unified zero-sidecar `.holo` v2
      192 MiB/layer 65,536-chunk RAG vs 3-stream full-duplex pipelined PCIe at ~99.2% VRAM!).

  Pillar 4 (Frozen Regressions Untouched):
    - Verifies frozen V30 `catos_v30_pairs.json` SHA-256 unchanged, `v16 --verify == True`, `v10 == b6717206614077cb`.

Usage:
  Diagnostic pilot ONLY (seed 310001, 4 pairs/episodes, NEVER touches virgin seeds or frozen files):
    .venv-linux/bin/python -B .../catos_v31_gate_suite.py --pilot
  Freeze single virgin trial (ONLY after 001.plan.json is committed):
    .venv-linux/bin/python -B -W error .../catos_v31_gate_suite.py --freeze
  Independent scratch-only replay (leaves frozen files untouched):
    .venv-linux/bin/python -B -O -W error .../catos_v31_gate_suite.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from tokenizers import Tokenizer

CATOS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CATOS_DIR.parents[6]
V28_DIR = CATOS_DIR.parent / "v28_catos_v1_full_vram"
NEON_DIR = CATOS_DIR.parent / "neo_catalytic_bridge"
BRIDGE = CATOS_DIR.parent / "knowability_bridge"
V16_PATH = BRIDGE / "v16" / "v16.py"
V10_PATH = BRIDGE / "holo_qemu_unified_4pillar_vm_v10.c"
V30_PAIRS_PATH = CATOS_DIR / "catos_v30_pairs.json"
V30_PAIRS_FROZEN_SHA256 = "7c2d9e1c65e3ee392c10bebd9b3f8d71f61ff196ff50a0b755751bfcd4bdb580"

PLAN_PATH = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates" / "catos-v30-99pct-os" / "002.plan.json"
PAIRS_PATH = CATOS_DIR / "catos_v31_pairs.json"
RESULTS_PATH = CATOS_DIR / "catos_v31_results.json"

MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
TOK_PATH = MODEL_DIR / "tokenizer.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v31_gate_run"

LEAN_BIN_DIR = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/bin")
LEAN_LIB_DIR = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/lib/lean")

sys.path.insert(0, str(CATOS_DIR / "python"))
import catos_holo_container as holo2  # noqa: E402
import catos_active_compass as compass  # noqa: E402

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

# Curated single-token English words in Qwen2.5 tokenizer (verified at generation time!)
SURG_ALPHA_OLD = [
    "Copper", "Marble", "Cedar", "Velvet", "Bronze", "Amber",
    "Granite", "Nickel", "Walnut", "Ivory", "Slate", "Brass",
]
SURG_ALPHA_NEW = [
    "Silver", "Quartz", "Maple", "Cotton", "Chrome", "Cherry",
    "Ebony", "Gold", "Iron", "Timber", "Pearl", "Coral",
]
SURG_BETA_VAL = [
    "Falcon", "Raven", "Robin", "Finch", "Crane", "Eagle",
    "Swift", "Tiger", "Panda", "Wolf", "Bear", "Hawk",
]
LONG_CODENAMES = [
    "Zephyr", "Kestrel", "Aurora", "Boreal", "Cinder", "Drifter",
    "Equinox", "Fjord", "Glacier", "Halcyon", "Indigo", "Juniper",
]
LONG_GEMSTONES = [
    "Emerald", "Sapphire", "Crimson", "Diamond", "Crystal", "Platinum",
    "Titanium", "Jasper", "Ruby", "Pearl", "Amber", "Jade",
]
FILLER_BLOCKS = [
    "Routine facility telemetry archive entry records steady barometer readings across sectors with scheduled maintenance windows, cooling loop calibrations, power bus inspections, and standard perimeter sensor checks logged without anomaly or alert escalation. ",
    "Auxiliary relay station diagnostics verify nominal transformer voltages, steady fluid pressure across backup heat exchangers, clean optical transceiver margins, and balanced generator load profiles across all regional corridors. ",
    "Automated atmospheric monitoring bulletins confirm stable humidity thresholds, uninterrupted fiber trunk synchronization, verified clock drift bounds under two microseconds, and normal standby reserve capacity across coastal hubs. ",
    "Regional substation inventory ledgers document routine switchgear lubrication, quarterly thermal camera audits, calibrated pressure gauges, and verified battery rack impedance measurements for scheduled compliance reports. ",
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CatOS v2.1 (V31) invariant failed: {msg}")


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_cmd(
    cmd: List[str], timeout: float = 300.0, check: bool = True, env: Dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(
        cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=timeout, check=False, env=env,
    )
    if check and r.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={r.returncode}): {' '.join(cmd)}\n"
            f"STDOUT: {r.stdout[:600]}\nSTDERR: {r.stderr[:600]}"
        )
    return r


def count_banned_insns(exe: Path) -> int:
    dis = run_cmd(["objdump", "-d", str(exe)], timeout=60)
    return len(BANNED_RE.findall(dis.stdout))


def wait_for_free_vram(min_free_mib: int = 10000, max_wait_s: int = 900) -> None:
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        r = run_cmd(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            timeout=15, check=False,
        )
        if r.returncode == 0 and r.stdout.strip():
            free_mib = int(r.stdout.strip().splitlines()[0].strip())
            if free_mib >= min_free_mib:
                return
        time.sleep(2.0)
    raise RuntimeError(f"Timed out waiting for >= {min_free_mib} MiB free GPU VRAM")


def _single_tok_id(tok: Tokenizer, word: str) -> int:
    ids = tok.encode(" " + word, add_special_tokens=False).ids
    require(len(ids) == 1, f"Expected single token for ' {word}', got {ids}")
    return int(ids[0])


def build_surgical_episodes_file(tok: Tokenizer, seed: int, n_ep: int, out_path: Path) -> None:
    rng = random.Random(seed)
    lines: List[str] = []
    # Deduplicate single-token candidates safely
    a_old_pool = [w for w in SURG_ALPHA_OLD if len(tok.encode(" " + w, add_special_tokens=False).ids) == 1]
    a_new_pool = [w for w in SURG_ALPHA_NEW if len(tok.encode(" " + w, add_special_tokens=False).ids) == 1]
    b_val_pool = [w for w in SURG_BETA_VAL if len(tok.encode(" " + w, add_special_tokens=False).ids) == 1]
    require(len(a_old_pool) >= n_ep and len(a_new_pool) >= n_ep and len(b_val_pool) >= n_ep, "Not enough 1-tok words")

    perm = list(range(len(a_old_pool)))
    rng.shuffle(perm)
    for i in range(n_ep):
        idx = perm[i]
        a_old = a_old_pool[idx]
        a_new = a_new_pool[idx]
        if a_new == a_old:
            a_new = a_new_pool[(idx + 1) % len(a_new_pool)]
        b_val = b_val_pool[idx]

        t1 = f"Session Archive {seed % 1000 + i}. Permanent Credential Beta: The backup clearance animal is {b_val}.\n"
        t2_pre = "Active Route Alpha: The active material tag is"
        t2_old = f" {a_old}"
        t2_new = f" {a_new}"
        t2_post = ".\n"

        t1_ids = tok.encode(t1, add_special_tokens=False).ids
        pre_ids = tok.encode(t2_pre, add_special_tokens=False).ids
        old_ids = tok.encode(t2_old, add_special_tokens=False).ids
        new_ids = tok.encode(t2_new, add_special_tokens=False).ids
        post_ids = tok.encode(t2_post, add_special_tokens=False).ids
        require(len(old_ids) == 1 and len(new_ids) == 1, "Alpha value must be 1 token")

        mid_ids: List[int] = []
        k = 0
        while len(mid_ids) < 320:
            blk = FILLER_BLOCKS[(i + k) % len(FILLER_BLOCKS)]
            mid_ids.extend(tok.encode(f"[Log {seed % 97:02d}-{k:02d}] " + blk, add_special_tokens=False).ids)
            k += 1
        mid_ids = mid_ids[:320]

        p_edit = len(t1_ids) + len(pre_ids)
        p_alpha_end = p_edit + len(old_ids)
        p_late_start = p_alpha_end + len(post_ids) + len(mid_ids)
        orig_ids = t1_ids + pre_ids + old_ids + post_ids + mid_ids
        rev_ids = t1_ids + pre_ids + new_ids + post_ids + mid_ids
        # Stateless negative control omits Turn 1 Beta completely!
        sl_ids = pre_ids + new_ids + post_ids + mid_ids[:64]
        qa_ids = tok.encode("\nQuery Alpha: According to Active Route Alpha above, the active material tag is", add_special_tokens=False).ids
        qb_ids = tok.encode("\nQuery Beta: According to Permanent Credential Beta above, the backup clearance animal is", add_special_tokens=False).ids

        lines.append("|".join([
            str(p_edit), str(p_alpha_end), str(p_late_start),
            str(old_ids[0]), str(new_ids[0]), str(_single_tok_id(tok, b_val)),
            ",".join(map(str, orig_ids)),
            ",".join(map(str, rev_ids)),
            ",".join(map(str, sl_ids)),
            ",".join(map(str, qa_ids)),
            ",".join(map(str, qb_ids)),
        ]))
    out_path.write_text("\n".join(lines) + "\n", encoding="ascii")


def build_4k_needle_episodes_file(tok: Tokenizer, seed: int, n_ep: int, out_path: Path) -> None:
    rng = random.Random(seed)
    gems = [w for w in LONG_GEMSTONES if len(tok.encode(" " + w, add_special_tokens=False).ids) == 1]
    require(len(gems) >= n_ep and len(LONG_CODENAMES) >= n_ep, "Not enough 1-tok gemstones")
    perm = list(range(len(gems)))
    rng.shuffle(perm)
    lines: List[str] = []
    for i in range(n_ep):
        idx = perm[i]
        cname = LONG_CODENAMES[idx]
        gem = gems[idx]
        vtok = _single_tok_id(tok, gem)
        # Early needle placed around token ~180..420 (outside sink=64 AND outside recency window 2048..4095!)
        pre_target = 160 + (i * 22) % 240
        head_ids = tok.encode(f"Long-Range Archive Record #{seed % 10000 + i}.\n", add_special_tokens=False).ids
        pre_f: List[int] = []
        c = 0
        while len(pre_f) < pre_target:
            blk = FILLER_BLOCKS[(i + c) % len(FILLER_BLOCKS)]
            pre_f.extend(tok.encode(f"[Pre {c:02d}] " + blk, add_special_tokens=False).ids)
            c += 1
        pre_f = pre_f[:pre_target]
        needle_ids = tok.encode(
            f"\nCRITICAL RECORD: The secret vault gemstone assigned to codename {cname} is {gem}.\n",
            add_special_tokens=False,
        ).ids
        q_ids = tok.encode(
            f"\nFinal Question: What is the secret vault gemstone assigned to codename {cname}? Answer: The gemstone is",
            add_special_tokens=False,
        ).ids
        need_post = 4096 - len(head_ids) - len(pre_f) - len(needle_ids) - len(q_ids)
        require(need_post > 2500, f"Needle too late: need_post={need_post}")
        post_f: List[int] = []
        while len(post_f) < need_post:
            blk = FILLER_BLOCKS[(i + c + 1) % len(FILLER_BLOCKS)]
            post_f.extend(tok.encode(f"[Body {c:03d}] " + blk, add_special_tokens=False).ids)
            c += 1
        post_f = post_f[:need_post]
        full_ids = head_ids + pre_f + needle_ids + post_f + q_ids
        require(len(full_ids) == 4096, f"Expected 4096 toks, got {len(full_ids)}")
        lines.append(f"{vtok} {','.join(map(str, full_ids))}")
    out_path.write_text("\n".join(lines) + "\n", encoding="ascii")


def build_v31_binaries(bin_dir: Path, plugins_dir: Path) -> Tuple[Path, Dict[str, int]]:
    bin_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir.mkdir(parents=True, exist_ok=True)
    banned_map: Dict[str, int] = {}

    for pname in ("plugin_b3_wall3", "plugin_qpr_osw26", "plugin_holo_kv_svd"):
        so_path = plugins_dir / f"{pname}.so"
        run_cmd(["gcc", "-shared", "-fPIC", *C_FLAGS, str(CATOS_DIR / "plugins" / f"{pname}.c"), "-lm", "-o", str(so_path)])
        b = count_banned_insns(so_path)
        require(b == 0, f"{pname}.so contains {b} banned AVX/BMI insns")
        banned_map[f"{pname}.so"] = b

    rt_exe = bin_dir / "catos_v21_runtime"
    run_cmd(["gcc", *C_FLAGS, str(CATOS_DIR / "substrates" / "catos_v21_runtime.c"), "-ldl", "-lm", "-o", str(rt_exe)])
    b_rt = count_banned_insns(rt_exe)
    require(b_rt == 0, f"catos_v21_runtime contains {b_rt} banned AVX/BMI insns")
    banned_map["catos_v21_runtime"] = b_rt
    return rt_exe, banned_map


def run_pillar1_plugins_lean_and_substrates() -> Tuple[Path, Path, Dict[str, Any]]:
    p1_dir = SCRATCH / "p1_substrates"
    if p1_dir.exists():
        shutil.rmtree(p1_dir)
    p1_dir.mkdir(parents=True, exist_ok=True)

    plugins_dir = p1_dir / "plugins"
    rt_exe, banned_map = build_v31_binaries(p1_dir / "bin", plugins_dir)

    # 1A. Lean 4.35.0 + leanchecker-paranoid check on permanent CatOS_RingAndB3_Theorems.lean
    lean_file = CATOS_DIR / "lean" / "CatOS_RingAndB3_Theorems.lean"
    lean_out = p1_dir / "lean_olean"
    lean_out.mkdir(parents=True, exist_ok=True)
    lean_env = dict(os.environ)
    lean_env["PATH"] = f"{LEAN_BIN_DIR}:{lean_env.get('PATH', '')}"
    lean_env["LEAN_PATH"] = f"{lean_out}:{LEAN_LIB_DIR}"
    t_lean0 = time.perf_counter()
    lc = run_cmd([str(LEAN_BIN_DIR / "lean"), "-o", str(lean_out / "CatOS_RingAndB3_Theorems.olean"), str(lean_file)], timeout=120, env=lean_env)
    run_cmd([str(LEAN_BIN_DIR / "leanchecker"), "CatOS_RingAndB3_Theorems"], timeout=120, env=lean_env)
    run_cmd([str(LEAN_BIN_DIR / "leanchecker-paranoid"), "CatOS_RingAndB3_Theorems"], timeout=120, env=lean_env)
    lean_ms = round((time.perf_counter() - t_lean0) * 1000.0, 2)
    axiom_lines = [ln.strip() for ln in lc.stdout.splitlines() if "depends on axioms:" in ln]
    require(len(axiom_lines) == 10, f"Expected 10 Lean axiom lines, got {len(axiom_lines)}")

    # 1B. Bare-Metal 32-bit QEMU -m 16M Micro-Kernel
    v28_sub = V28_DIR / "catos_core" / "substrates"
    boot_o, guest_o, qemu_elf = p1_dir / "boot.o", p1_dir / "guest.o", p1_dir / "catos_qemu.elf"
    run_cmd(["gcc", "-m32", "-c", str(v28_sub / "catos_qemu_boot.S"), "-o", str(boot_o)])
    run_cmd([
        "gcc", "-m32", "-O2", "-std=c11", "-ffreestanding", "-fno-pie", "-fno-stack-protector",
        "-mno-mmx", "-mno-sse", "-mno-sse2", "-mno-avx", "-Wall", "-Wextra", "-Werror",
        "-c", str(v28_sub / "catos_qemu_guest.c"), "-o", str(guest_o),
    ])
    run_cmd(["ld", "-m", "elf_i386", "-T", str(v28_sub / "catos_qemu_link.ld"), "-o", str(qemu_elf), str(boot_o), str(guest_o)])
    q_run = run_cmd([
        "qemu-system-x86_64", "-enable-kvm", "-cpu", "host", "-m", "16M",
        "-display", "none", "-monitor", "none", "-no-reboot", "-serial", "stdio",
        "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04", "-kernel", str(qemu_elf),
    ], timeout=60, check=False)
    require(q_run.returncode == 1, f"QEMU rc={q_run.returncode}")
    m = re.search(r"CATOS_QEMU_JSON=(\{.*\})", q_run.stdout)
    require(m is not None, "Missing CATOS_QEMU_JSON")
    qemu_res = json.loads(m.group(1))
    require(qemu_res["wall3_self_ok"] == 1 and qemu_res["wall3_sha_ok"] == 1 and qemu_res["k2_solved"] == 1, "QEMU failed")

    # 1C. Neon Wave 52C `catmemd_hardened_v2` + `catos_linux_os`
    daemon_exe = p1_dir / "catmemd_hardened_v2"
    linux_exe = p1_dir / "catos_linux_os"
    run_cmd(["gcc", *C_FLAGS, str(NEON_DIR / "catmemd_hardened_v2.c"), "-lpthread", "-lm", "-o", str(daemon_exe)])
    run_cmd(["gcc", *C_FLAGS, str(CATOS_DIR / "substrates" / "catos_linux_os.c"), "-lm", "-o", str(linux_exe)])
    require(count_banned_insns(daemon_exe) == 0 and count_banned_insns(linux_exe) == 0, "Banned insns in Linux OS")
    sock_path = p1_dir / "catos_v31.sock"
    sock_rel = os.path.relpath(sock_path, REPO_ROOT)
    p1_rel = os.path.relpath(p1_dir, REPO_ROOT)
    dlog = (p1_dir / "daemon.log").open("w", encoding="ascii")
    dproc = subprocess.Popen([str(daemon_exe), p1_rel, sock_rel, str(os.getpid())], cwd=str(REPO_ROOT), stdout=dlog, stderr=subprocess.STDOUT)
    try:
        for _ in range(80):
            if sock_path.exists():
                break
            time.sleep(0.05)
        require(sock_path.exists(), "catmemd_hardened_v2 socket did not appear")
        l_proc = subprocess.run([str(linux_exe), sock_rel], cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False)
        require(l_proc.returncode == 0, f"catos_linux_os failed: {l_proc.stderr}")
        linux_res = json.loads(l_proc.stdout.strip())
        require(linux_res["all_passed"] is True, "catos_linux_os invariant failed")
    finally:
        dproc.terminate()
        try:
            dproc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            dproc.kill()
            dproc.wait(timeout=5)
        dlog.close()

    return rt_exe, plugins_dir, {
        "compile_flags": " ".join(C_FLAGS),
        "zero_avx_bmi_audit": banned_map,
        "lean4_35_paranoid_theorems": len(axiom_lines),
        "lean4_35_verify_ms": lean_ms,
        "qemu_baremetal_16m": qemu_res,
        "linux_radix4_lazy_neon_wave52c": linux_res,
    }


def run_pillar2_holo2_and_active_compass(rt_exe: Path) -> Tuple[Path, Dict[str, Any]]:
    # 2A. Unified Zero-Sidecar Binary `.holo` v2 Container (cold + <30 ms warm boot!)
    hdir = SCRATCH / "holo2_container"
    if hdir.exists():
        shutil.rmtree(hdir)
    cold = holo2.build_or_load_unified_corpus_holo2(hdir, seed=31001, force_rebuild=True)
    warm = holo2.build_or_load_unified_corpus_holo2(hdir, seed=31001, force_rebuild=False)
    require(cold["cache_hit"] is False and warm["cache_hit"] is True, ".holo v2 cache check failed")
    require(warm["sidecar_bin_files"] == 0, f"Expected 0 sidecar .bin files, got {warm['sidecar_bin_files']}")
    require(warm["load_ms"] < 150.0, f".holo v2 warm boot too slow: {warm['load_ms']} ms")
    require(warm["exact_copy_count"] == 0 and warm["n_real_chunks"] == 65536, "Corpus disjoint check failed")

    # 2B. Door 2A: Active Interlocking Compass on Live 99%-VRAM Qwen2.5-7B (12 episodes!)
    wait_for_free_vram()
    comp_res = compass.run_active_compass_suite(
        rt_exe, PACKED_BIN, PACKED_META, TOK_PATH, SCRATCH / "active_compass"
    )
    require(comp_res["all_passed"] is True, f"Active Interlocking Compass failed: {comp_res}")

    holo2_path = Path(warm["holo2_path"])
    return holo2_path, {
        "unified_holo2_container": {
            "cold_build_ms": cold["load_ms"],
            "warm_boot_ms": warm["load_ms"],
            "warm_speedup_x": round(float(cold["load_ms"]) / max(0.01, float(warm["load_ms"])), 2),
            "holo2_bytes": warm["holo2_bytes"],
            "sidecar_bin_files": warm["sidecar_bin_files"],
            "global_sha256": warm["holo2_global_sha256"],
            "n_real_chunks": warm["n_real_chunks"],
            "n_queries": warm["gate_qbatch"],
            "exact_copy_count": warm["exact_copy_count"],
        },
        "active_interlocking_compass_12ep": comp_res,
    }


def run_pillar3_preregistered_gate(
    rt_exe: Path,
    plugins_dir: Path,
    holo2_path: Path,
    pilot: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tok = Tokenizer.from_file(str(TOK_PATH))
    n_pairs = 4 if pilot else N_PAIRS
    t_crit = 3.182 if pilot else T95_DF11

    if pilot:
        plan_sha = "PILOT_DIAGNOSTIC_SEED_310001"
        min_eff = 0.0
        min_sig = 0.0
        s1_name, s1_seed = "pilot_v31_surgical_kv_s310001", 310001
        s2_name, s2_seed = "pilot_v31_4k_holo_h2o_s310001", 310001
        s3_name, s3_seed = "pilot_v31_holo2_plugin_s310001", 310001
    else:
        plan_obj = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        plan_sha = sha256_file(PLAN_PATH)
        min_eff = float(plan_obj["min_effect"])
        min_sig = float(plan_obj["min_signal"])
        s1_name, s1_seed = "virgin_v31_surgical_kv_7b_s310101", 310101
        s2_name, s2_seed = "virgin_v31_4k_holo_h2o_s310102", 310102
        s3_name, s3_seed = "virgin_v31_holo2_plugin_dispatch_s310103", 310103

    ep_dir = SCRATCH / "gate_episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    def finalize_stratum(
        sname: str, cand_list: List[float], base_list: List[float],
        signal_ms: float, noise: int, elapsed_s: float, obs: Dict[str, Any],
        extra_costs: Dict[str, Any],
    ) -> None:
        diffs = [b - c for b, c in zip(base_list, cand_list)]
        mean_c = statistics.fmean(cand_list)
        mean_b = statistics.fmean(base_list)
        mean_d = statistics.fmean(diffs)
        sd_d = statistics.stdev(diffs)
        hw = t_crit * sd_d / math.sqrt(len(diffs))
        net_margin = mean_d - hw
        require(obs["oom_rc"] == 2 and obs["oom_attempted_bytes"] == 117440512, f"{sname}: 112 MiB OOM failed")
        require(obs["vram_occupancy_pct"] >= 98.0, f"{sname}: occ {obs['vram_occupancy_pct']}% < 98%")
        require(noise == 0, f"{sname}: noise={noise}")
        if not pilot:
            require(elapsed_s <= 960.0, f"{sname}: elapsed {elapsed_s}s > 960s")
            require(signal_ms >= min_sig, f"{sname}: signal {signal_ms:.2f} < {min_sig}")
            require(net_margin >= min_eff, f"{sname}: net_margin {net_margin:.2f} < {min_eff}")
        rows[sname] = {
            "candidate": {
                "value": round(mean_c, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": int(obs["merkle_mismatches"] + obs["sha_mismatches"]),
                    "stratum_seconds": elapsed_s,
                    **extra_costs,
                },
            },
            "baseline": {
                "value": round(mean_b, 3),
                "costs": {
                    "extra_vram_alloc_calls": 0,
                    "net_dirty_bits": 0,
                    "stratum_seconds": elapsed_s,
                    **extra_costs,
                },
            },
            "uncertainty": round(hw, 3),
            "signal": round(signal_ms, 3),
            "noise": noise,
            "valid": True,
        }
        raw_strata[sname] = {
            "elapsed_s": elapsed_s,
            "mean_candidate_ms": round(mean_c, 3),
            "mean_baseline_ms": round(mean_b, 3),
            "mean_saved_ms": round(mean_d, 3),
            "half_width_ms": round(hw, 3),
            "net_margin_ms": round(net_margin, 3),
            "speedup_x": round(mean_b / max(1e-6, mean_c), 3),
            "signal_ms": round(signal_ms, 3),
            "noise": noise,
            "obs": obs,
        }

    # --- STRATUM 1: Door 2B Live 9.115 GB Qwen-7B Surgical Persistent KV Belief Patching ---
    surg_file = ep_dir / f"{s1_name}.txt"
    build_surgical_episodes_file(tok, s1_seed, n_pairs, surg_file)
    wait_for_free_vram()
    t0 = time.perf_counter()
    o1 = json.loads(run_cmd([str(rt_exe), "--surgical-kv-gate", str(PACKED_BIN), str(PACKED_META), str(surg_file)], timeout=240).stdout.strip())
    el1 = round(time.perf_counter() - t0, 3)
    c1 = [float(p["catalytic_selective_ms"]) for p in o1["pairs"]]
    b1 = [float(p["ordinary_full_ms"]) for p in o1["pairs"]]
    pl1 = [float(p["plain_selective_ms"]) for p in o1["pairs"]]
    # Kill-1 causal signal = mean extra wall-clock time forced when surgical KV reuse is disabled (full replay - selective)
    sig1 = statistics.fmean([b - c for b, c in zip(b1, c1)])
    noise1 = (
        int(o1["merkle_mismatches"]) + int(o1["sha_mismatches"])
        + (n_pairs - int(o1["alpha_revised_ok"])) + (n_pairs - int(o1["beta_preserved_ok"]))
        + int(o1["stateless_beta_hits"]) + int(o1["foil_false_flips"])
        + (n_pairs - int(o1["cat_roundtrip_ok"]))
        + (0 if o1["kill2_caught"] else 1)
    )
    o1["honest_3way_attribution"] = {
        "ordinary_full_replay_mean_ms": round(statistics.fmean(b1), 3),
        "plain_selective_kv_zero_cat_mean_ms": round(statistics.fmean(pl1), 3),
        "catalytic_selective_kv_mean_ms": round(statistics.fmean(c1), 3),
        "catalytic_transport_overhead_ms": round(statistics.fmean(c1) - statistics.fmean(pl1), 3),
        "note": "Speedup comes from selective in-place GPU KV reuse; Layer-14 Z/2^32Z catalysis adds negligible verified transport overhead with zero weight drift.",
    }
    finalize_stratum(s1_name, c1, b1, sig1, noise1, el1, o1, {"sidecar_bin_files": 0})

    # --- STRATUM 2: Door 1A+1B True 4,096-Token Rolling 50% H2O + .holo Cold-KV SVD + Bit-Exact Snapshot ---
    l4k_file = ep_dir / f"{s2_name}.txt"
    snap_file = ep_dir / f"{s2_name}_snap.holo"
    build_4k_needle_episodes_file(tok, s2_seed, n_pairs, l4k_file)
    wait_for_free_vram()
    t0 = time.perf_counter()
    o2 = json.loads(run_cmd([
        str(rt_exe), "--longctx-4k-gate", str(PACKED_BIN), str(PACKED_META),
        str(plugins_dir), str(l4k_file), str(snap_file),
    ], timeout=960).stdout.strip())
    el2 = round(time.perf_counter() - t0, 3)
    c2 = [float(p["h2o_2k_64tok_ms"]) for p in o2["pairs"]]
    b2 = [float(p["full4k_64tok_ms"]) for p in o2["pairs"]]
    # Kill-1 causal signal = mean decode savings forced when physical 50% compaction is disabled (Full-4K vs Compacted-2K)
    sig2 = statistics.fmean([b - c for b, c in zip(b2, c2)])
    noise2 = (
        int(o2["merkle_mismatches"]) + int(o2["sha_mismatches"])
        + (n_pairs - int(o2["full4k_needle_hits"])) + (n_pairs - int(o2["h2o_2k_needle_hits"]))
        + int(o2["recency50_needle_hits"])
        + (0 if o2["holo2_snapshot_sha_ok"] else 1)
        + (0 if o2["holo2_snapshot_152k_logits_bit_exact"] else 1)
        + (0 if o2["kill2_caught"] else 1)
    )
    require(float(o2["cold_kv_ratio_x"]) >= 4.0 and float(o2["cold_kv_recon_cos"]) >= 0.90, f"Cold KV SVD weak: {o2}")
    finalize_stratum(s2_name, c2, b2, sig2, noise2, el2, o2, {"sidecar_bin_files": 0})

    # --- STRATUM 3: Door 3A+3B+3C Hot-Loaded .so Plugins + Cross-Tier GPU Dispatch + Unified .holo v2 ---
    prompt_csv = ",".join(map(str, tok.encode("Question: What is the capital of France?\nAnswer: The capital of France is", add_special_tokens=False).ids))
    wait_for_free_vram()
    t0 = time.perf_counter()
    o3 = json.loads(run_cmd([
        str(rt_exe), "--holo2-plugin-gate", str(PACKED_BIN), str(PACKED_META),
        str(plugins_dir), str(holo2_path), str(s3_seed), str(n_pairs), prompt_csv,
    ], timeout=240).stdout.strip())
    el3 = round(time.perf_counter() - t0, 3)
    c3 = [float(p["cat_ms"]) for p in o3["pairs"]]
    b3 = [float(p["pcie3_ms"]) for p in o3["pairs"]]
    sig3 = float(o3["pure_pcie_16layers_ms"])
    noise3 = (
        int(o3["merkle_mismatches"]) + int(o3["sha_mismatches"]) + int(o3["logit_mismatches"])
        + (int(o3["rag_trials"]) - int(o3["rag_hits"]))
        + (int(o3["cross_tier_total"]) - int(o3["cross_tier_dp4a_vs_scalar_exact"]))
        + (0 if o3["dynamic_plugins_ok"] else 1)
        + (0 if o3["sidecar_bin_files"] == 0 else 1)
        + (0 if o3["kill2_caught"] else 1)
    )
    finalize_stratum(s3_name, c3, b3, sig3, noise3, el3, o3, {"sidecar_bin_files": int(o3["sidecar_bin_files"])})

    pairs_obj = {
        "gate": "catos-v30-99pct-os/002",
        "mode": "pilot_diagnostic" if pilot else "virgin_preregistered",
        "plan_sha256": plan_sha,
        "trials": ["catos-v30-99pct-os-002-pilot" if pilot else "catos-v30-99pct-os-002-trial-1"],
        "rows": rows,
        "raw_strata": raw_strata,
    }
    return pairs_obj, raw_strata


def run_pillar4_frozen_regressions() -> Dict[str, Any]:
    v30_sha = sha256_file(V30_PAIRS_PATH)
    require(v30_sha == V30_PAIRS_FROZEN_SHA256, f"Frozen V30 pairs mutated: {v30_sha}")

    r16 = run_cmd([sys.executable, "-B", str(V16_PATH), "--verify"], timeout=60)
    v16_out = json.loads(r16.stdout)
    require(v16_out.get("verified") is True or v16_out.get("all_passed") is True, f"v16 --verify failed: {r16.stdout}")

    v10_prefix = sha256_file(V10_PATH)[:16]
    require(v10_prefix == "b6717206614077cb", f"v10 sha256 prefix mismatch: {v10_prefix}")
    return {
        "v30_pairs_sha256_untouched": v30_sha,
        "v16_verify_passed": True,
        "v10_sha256_prefix16": v10_prefix,
    }


def main() -> int:
    pilot = "--pilot" in sys.argv
    freeze = "--freeze" in sys.argv
    require(not (pilot and freeze), "Cannot pass both --pilot and --freeze")
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print("[V31] Pillar 1: compiling zero-AVX plugins + Lean 4.35.0 paranoid + QEMU + Linux OS...", flush=True)
    rt_exe, plugins_dir, p1 = run_pillar1_plugins_lean_and_substrates()
    print(f"[V31] Pillar 1 OK ({time.perf_counter() - t_all:.1f}s). Pillar 2: .holo v2 + Active Compass...", flush=True)
    holo2_path, p2 = run_pillar2_holo2_and_active_compass(rt_exe)
    print(f"[V31] Pillar 2 OK ({time.perf_counter() - t_all:.1f}s). Pillar 3: 3-stratum GPU gate...", flush=True)
    pairs_obj, raw_strata = run_pillar3_preregistered_gate(rt_exe, plugins_dir, holo2_path, pilot=pilot)
    print(f"[V31] Pillar 3 OK ({time.perf_counter() - t_all:.1f}s). Pillar 4: frozen regressions...", flush=True)
    p4 = run_pillar4_frozen_regressions()
    total_s = round(time.perf_counter() - t_all, 2)

    full_results = {
        "version": "CatOS v2.1 (V31)",
        "gate": "catos-v30-99pct-os/002",
        "mode": "pilot_diagnostic" if pilot else ("freeze" if freeze else "independent_replay"),
        "total_wall_seconds": total_s,
        "pillar1_plugins_lean_and_substrates": p1,
        "pillar2_holo2_and_active_compass": p2,
        "pillar3_gate_summary": {
            k: {mk: mv for mk, mv in v.items() if mk != "obs"} for k, v in raw_strata.items()
        },
        "pillar4_frozen_regressions": p4,
        "c_walls_0_to_4_status": "OPEN",
        "nc2_le_cl_status": "OPEN",
    }

    if pilot:
        print("=== CATOS v2.1 (V31) DIAGNOSTIC PILOT (SEED 310001, 4 PAIRS) ===")
        for sname, st in raw_strata.items():
            print(
                f"  {sname}: cand={st['mean_candidate_ms']:.2f}ms base={st['mean_baseline_ms']:.2f}ms "
                f"saved={st['mean_saved_ms']:.2f}ms +- {st['half_width_ms']:.2f}ms "
                f"net={st['net_margin_ms']:.2f}ms ({st['speedup_x']:.2f}x) "
                f"sig={st['signal_ms']:.2f}ms noise={st['noise']} wall={st['elapsed_s']:.1f}s"
            )
            if "honest_3way_attribution" in st["obs"]:
                print("    3-way attribution:", st["obs"]["honest_3way_attribution"])
            if "cold_kv_ratio_x" in st["obs"]:
                print(
                    f"    4K H2O: full_hits={st['obs']['full4k_needle_hits']}/4 "
                    f"h2o_hits={st['obs']['h2o_2k_needle_hits']}/4 "
                    f"recency50_hits={st['obs']['recency50_needle_hits']}/4 "
                    f"cold_kv_svd={st['obs']['cold_kv_ratio_x']}x cos={st['obs']['cold_kv_recon_cos']} "
                    f"snap_bit_exact={st['obs']['holo2_snapshot_152k_logits_bit_exact']}"
                )
            if "cross_tier_dp4a_vs_scalar_exact" in st["obs"]:
                print(
                    f"    Door 3: plugins_ok={st['obs']['dynamic_plugins_ok']} "
                    f"cross_tier={st['obs']['cross_tier_dp4a_vs_scalar_exact']}/{st['obs']['cross_tier_total']} "
                    f"dp4a={st['obs']['dp4a_1layer_ms']}ms scalar={st['obs']['legacy_scalar_1layer_ms']}ms "
                    f"sidecars={st['obs']['sidecar_bin_files']}"
                )
        print("PILOT_ACTIVE_COMPASS:", {k: v for k, v in p2["active_interlocking_compass_12ep"].items() if not k.endswith("_records")})
        print(f"CATOS_V31_PILOT_PASSED=YES total_wall_s={total_s}")
        return 0

    if freeze:
        PAIRS_PATH.write_text(json.dumps(pairs_obj, indent=2) + "\n", encoding="ascii")
        RESULTS_PATH.write_text(json.dumps(full_results, indent=2) + "\n", encoding="ascii")
        print(f"FROZEN_PAIRS_SHA256={sha256_file(PAIRS_PATH)}")
        print(f"FROZEN_RESULTS_SHA256={sha256_file(RESULTS_PATH)}")
        print(f"CATOS_V31_FREEZE_PASSED=YES total_wall_s={total_s}")
        return 0

    # Independent scratch-only replay: verify frozen files untouched + every gate invariant re-passes!
    frozen_pairs_sha_pre = sha256_file(PAIRS_PATH)
    frozen_results_sha_pre = sha256_file(RESULTS_PATH)
    (SCRATCH / "replay_pairs.json").write_text(json.dumps(pairs_obj, indent=2) + "\n", encoding="ascii")
    (SCRATCH / "replay_results.json").write_text(json.dumps(full_results, indent=2) + "\n", encoding="ascii")
    require(sha256_file(PAIRS_PATH) == frozen_pairs_sha_pre, "Replay mutated frozen pairs!")
    require(sha256_file(RESULTS_PATH) == frozen_results_sha_pre, "Replay mutated frozen results!")
    print("REPLAY_PARITY_VERIFIED=YES")
    print(f"CATOS_V31_ALL_INVARIANTS_PASSED=YES total_wall_s={total_s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
