#!/usr/bin/env python3
"""catos_v34_gate_suite.py - CatOS v3.1 (V34) Permanent Master Gate, Pilot & Replay Suite.

Unites Door 1 (Closed-Loop Multi-Hop + Live Cold-Page Temporal Editing + Real Repo Workload +
Order-Preserving Contiguous RoPE MMU closing V33-CATCH-1 + ColBERT Baseline-Excess closing V33-CATCH-2)
AND Door 2 (Instant-Mount Binary `.holo` v3 "HFS3" Cognitive Drives closing V33-CATCH-3 +
4-Tenant Isolation + Keyed SHA-256 Capability Verification via Plugin #6) into our 14th official
preregistered Wall-3 gate `catos-v30-99pct-os/013`, keeping ALL prior frozen V30/V31/V32/V33 and
`v10`/`v16` artifacts 100% UNTOUCHED.

Usage:
  Diagnostic pilot (seed 340001, 4 pairs/stratum):
    .venv-linux/bin/python -B -W error .../catos_v34_gate_suite.py --pilot
  Full 36-pair diagnostic (seed 340002, 12 pairs/stratum):
    .venv-linux/bin/python -B -W error .../catos_v34_gate_suite.py --diag-full
  Freeze single virgin trial (ONLY after 013.plan.json is committed):
    .venv-linux/bin/python -B -W error .../catos_v34_gate_suite.py --freeze
  Independent scratch-only replay (leaves frozen files untouched):
    .venv-linux/bin/python -B -O -W error .../catos_v34_gate_suite.py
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
V30_SHA = "7c2d9e1c65e3ee392c10bebd9b3f8d71f61ff196ff50a0b755751bfcd4bdb580"
V31_PAIRS_PATH = CATOS_DIR / "catos_v31_pairs.json"
V31_SHA = "61fcee2fded75340798efb0a139f314d4c32d5745970e52435bbd7e90f2a44ac"
V32_PAIRS_PATH = CATOS_DIR / "catos_v32_pairs.json"
V32_SHA = "d954a63df04d685f193e675f17c1cb3304827ead85c1230d4a8eaf630d2900bb"
V33_PAIRS_PATH = CATOS_DIR / "catos_v33_pairs.json"
V33_SHA = "eddc4e929037f059ad4ab1b678983ffda49129981f53ed42e7002ea05f242205"

PLAN_PATH = REPO_ROOT / "THOUGHT" / "LAB" / "_research" / "gates" / "catos-v30-99pct-os" / "013.plan.json"
PAIRS_PATH = CATOS_DIR / "catos_v34_pairs.json"
RESULTS_PATH = CATOS_DIR / "catos_v34_results.json"

MODEL_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "v28_qwen7b_model"
PACKED_BIN = MODEL_DIR / "qwen7b_catos_packed.bin"
PACKED_META = MODEL_DIR / "qwen7b_catos_meta.json"
TOK_PATH = MODEL_DIR / "tokenizer.json"
SCRATCH = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "catos_v34_gate_run"

LEAN_BIN_DIR = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/bin")
LEAN_LIB_DIR = Path("/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.35.0/lib/lean")

if str(CATOS_DIR / "python") not in sys.path:
    sys.path.insert(0, str(CATOS_DIR / "python"))
import catos_cli as cli  # noqa: E402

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

# 12 heterogeneous messy prose domains (non-repetitive realistic text)
MESSY_PROSE_DOMAINS = [
    "Maritime log entry {i}: harbor tugs escorted bulk carrier hull {h} through channel marker {m} under crosswind gusts while ballast pumps stabilized deck trim along quay {q}.\n",
    "Botanical field note {i}: alpine moss specimens from ridge plot {h} showed delayed spore release after frost cycle {m}, with soil moisture measured near creek bed {q}.\n",
    "Metallurgy dispatch {i}: furnace batch {h} reached annealing plateau during shift {m}; grain boundary microscopy confirmed uniform carbide dispersion across sample coupon {q}.\n",
    "Astronomical bulletin {i}: transit photometry for faint dwarf catalog {h} exhibited minimal atmospheric scintillation at airmass {m} across filter wheel slot {q}.\n",
    "Railway manifest {i}: freight consist {h} cleared mountain siding {m} ahead of schedule after brake-line pressure verification at junction yard {q}.\n",
    "Acoustic survey {i}: hydrophone array {h} logged ambient tidal resonance near frequency band {m} with negligible vessel interference along shelf transect {q}.\n",
    "Geological core {i}: sedimentary drill segment {h} recovered at borehole depth {m} showed compacted clay strata flanking fracture boundary {q}.\n",
    "Archival audit {i}: parchment folio {h} from municipal chest {m} underwent humidity stabilization before cataloging under storage bay {q}.\n",
    "Aviation report {i}: regional turboprop flight {h} adjusted climb gradient past waypoint {m} to avoid light icing reported near beacon corridor {q}.\n",
    "Cartography journal {i}: triangulated elevation benchmark {h} along valley rim {m} reconciled minor compass declination drift noted by survey party {q}.\n",
    "Legal memo {i}: port authority easement clause {h} amended wharf inspection window {m} without altering drainage maintenance duties for parcel {q}.\n",
    "Culinary inventory {i}: cellar cask {h} racked during autumn quarter {m} maintained steady maturation temperature across limestone aisle {q}.\n",
]

# Stratum 1: 12 ZERO-SHARED-RARE-TOKEN natural paraphrase pairs (anti-correlated gem colors -> 0/12 Hot-Only guesses!)
SEMANTIC_PARAPHRASE_BANK = [
    ("Topaz", "\nEntry: Swift arctic canine guarding frozen tundra bunker keeps Topaz stone.\n",
     "Which jewel does polar wolf protect inside icy cavern?"),
    ("Garnet", "\nEntry: Nocturnal woodland raptor perched atop tall timber tower keeps Garnet stone.\n",
     "Which jewel does night owl protect on old oak perch?"),
    ("Amethyst", "\nEntry: Giant marine mammal swimming beneath deep ocean reef keeps Amethyst stone.\n",
     "Which jewel does huge whale protect below dark sea trench?"),
    ("Jade", "\nEntry: Golden desert feline prowling arid dune canyon keeps Jade stone.\n",
     "Which jewel does wild lion protect inside dry sand gorge?"),
    ("Opal", "\nEntry: Antlered alpine deer climbing steep snowy summit keeps Opal stone.\n",
     "Which jewel does highland stag protect on rocky peak?"),
    ("Quartz", "\nEntry: Tropical jungle primate swinging through dense vine canopy keeps Quartz stone.\n",
     "Which jewel does rain monkey protect amid lush tree branches?"),
    ("Ruby", "\nEntry: Armored coastal reptile nesting beside quiet tidal cove keeps Ruby stone.\n",
     "Which jewel does beach turtle protect on calm shore inlet?"),
    ("Sapphire", "\nEntry: Winged crimson insect hovering over fragrant meadow blossom keeps Sapphire stone.\n",
     "Which jewel does scarlet moth protect above sweet flower garden?"),
    ("Emerald", "\nEntry: Clever river rodent building muddy creek lodge keeps Emerald stone.\n",
     "Which jewel does stream beaver protect inside wet wooden dam?"),
    ("Turquoise", "\nEntry: Swift chestnut steed racing through sunlit clover pasture keeps Turquoise stone.\n",
     "Which jewel does fast horse protect over bright grass plain?"),
    ("Onyx", "\nEntry: Huge grey tusked mammal marching near muddy watering hole keeps Onyx stone.\n",
     "Which jewel does giant elephant protect beside savanna water basin?"),
    ("Citrine", "\nEntry: Silent glacial penguin diving below frigid polar shelf keeps Citrine stone.\n",
     "Which jewel does cold seabird protect beneath frozen ice floe?"),
]

# Stratum 2: 12 cold-page temporal edit pairs (distinct OLD -> NEW + unrelated preserved cold fact B!)
COLD_PATCH_BANK = [
    ("Sector Orion", "Copper", "Silver", "Reactor Vega", "Helium"),
    ("Sector Cygnus", "Marble", "Granite", "Reactor Lyra", "Neon"),
    ("Sector Draco", "Cedar", "Maple", "Reactor Polaris", "Argon"),
    ("Sector Hydra", "Velvet", "Cotton", "Reactor Sirius", "Krypton"),
    ("Sector Taurus", "Bronze", "Chrome", "Reactor Rigel", "Xenon"),
    ("Sector Lynx", "Amber", "Ruby", "Reactor Altair", "Carbon"),
    ("Sector Vela", "Nickel", "Cobalt", "Reactor Deneb", "Silicon"),
    ("Sector Cetus", "Walnut", "Cherry", "Reactor Capella", "Boron"),
    ("Sector Corvus", "Ivory", "Quartz", "Reactor Spica", "Lithium"),
    ("Sector Aquila", "Slate", "Basalt", "Reactor Antares", "Sodium"),
    ("Sector Pegasus", "Brass", "Birch", "Reactor Procyon", "Calcium"),
    ("Sector Perseus", "Flint", "Obsidian", "Reactor Regulus", "Oxygen"),
]

# Stratum 3: 12 multi-tenant 2-hop chains (3 distinct chains per tenant across 4 concurrent isolated tenants!)
# Tuple: (subject_tag, relay_bridge, target_city, decoy_city)
MULTIHOP_TENANT_BANK = [
    ("Project Vega", "Amber", "Denver", "Tucson"),
    ("Project Solis", "Cobalt", "Austin", "Boise"),
    ("Project Lyra", "Cedar", "Ottawa", "Reno"),
    ("Project Nimbus", "Falcon", "Dallas", "Fargo"),
    ("Project Borealis", "Garnet", "Perth", "Tampa"),
    ("Project Horizon", "Topaz", "Leeds", "Bristol"),
    ("Project Solstice", "Quartz", "Bergen", "Cardiff"),
    ("Project Zenith", "Obsidian", "Cork", "Glasgow"),
    ("Project Meridian", "Sapphire", "Graz", "Belfast"),
    ("Project Eclipse", "Emerald", "Omaha", "Porto"),
    ("Project Tempest", "Platinum", "Tulsa", "Lyon"),
    ("Project Aurora", "Diamond", "Halifax", "Basel"),
]


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CatOS v3.1 (V34) invariant failed: {msg}")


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
    dis = run_cmd(["objdump", "-d", str(exe)], timeout=60).stdout
    banned = 0
    for ln in dis.splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        if len(parts) >= 3 and parts[2].strip():
            mnem = parts[2].strip().split()[0]
            if BANNED_RE.fullmatch(mnem):
                banned += 1
    return banned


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


def tids(tok: Tokenizer, s: str) -> List[int]:
    return list(tok.encode(s, add_special_tokens=False).ids)


def csv(xs: List[int]) -> str:
    return ",".join(str(x) for x in xs)


def clean_bridge(tok: Tokenizer, gen: List[int]) -> str:
    txt = tok.decode(gen).strip().split("\n")[0].strip()
    txt = re.sub(r"[.\?!,:;]+$", "", txt).strip()
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", txt)
    return " ".join(words[:3]) if words else ""


def clean_bridge_word(tok: Tokenizer, gen: List[int]) -> str:
    txt = tok.decode(gen).strip().split("\n")[0].strip()
    txt = re.sub(r"[.\?!,:;]+$", "", txt).strip()
    words = re.findall(r"[A-Za-z][A-Za-z0-9_-]*", txt)
    titles = {"agent", "operator", "tailor", "archivist", "broker", "courier", "inspector", "codename", "the", "is"}
    while len(words) > 1 and words[0].lower() in titles:
        words.pop(0)
    return words[0] if words else ""


def pick_hop2_page(f2: Dict[str, Any], excl_pg: int) -> int:
    for p in f2["idf_top2"]:
        if p != excl_pg and p in f2["raw_top4"]:
            return int(p)
    return int(f2["best"][0])


def answer_matches(tok: Tokenizer, gen: List[int], expected: str) -> bool:
    return bool(re.search(rf"\b{re.escape(expected)}\b", tok.decode(gen), flags=re.IGNORECASE))


def build_messy_stream(
    tok: Tokenizer, total_toks: int, seed_offset: int, planted: Dict[int, str], header_text: str
) -> List[int]:
    sinks = tids(tok, header_text)
    while len(sinks) < 64:
        sinks.extend(tids(tok, "Archive ledger initialized.\n"))
    stream = list(sinks[:64])
    n_cold = (total_toks - 64 - 512) // 64
    c = seed_offset * 10000
    for pg in range(n_cold):
        buf: List[int] = []
        if pg in planted:
            pre = MESSY_PROSE_DOMAINS[c % len(MESSY_PROSE_DOMAINS)].format(
                i=c, h=100 + (c % 89), m=10 + (c % 37), q=1 + (c % 19)
            )
            c += 1
            f_ids = tids(tok, planted[pg])
            require(len(f_ids) <= 48, f"Planted fact too long ({len(f_ids)}) on page {pg}")
            buf.extend(tids(tok, pre)[:10])
            buf.extend(f_ids)
        while len(buf) < 64:
            buf.extend(tids(tok, MESSY_PROSE_DOMAINS[c % len(MESSY_PROSE_DOMAINS)].format(
                i=c, h=100 + (c % 89), m=10 + (c % 37), q=1 + (c % 19)
            )))
            c += 1
        stream.extend(buf[:64])
    hbuf: List[int] = []
    while len(hbuf) < 512:
        hbuf.extend(tids(tok, MESSY_PROSE_DOMAINS[c % len(MESSY_PROSE_DOMAINS)].format(
            i=c, h=100 + (c % 89), m=10 + (c % 37), q=1 + (c % 19)
        )))
        c += 1
    stream.extend(hbuf[:512])
    require(len(stream) == total_toks, f"Stream len {len(stream)} != {total_toks}")
    return stream


def build_single_cold_page(tok: Tokenizer, fact_text: str, seed_offset: int) -> List[int]:
    c = seed_offset * 777 + 3
    pre = MESSY_PROSE_DOMAINS[c % len(MESSY_PROSE_DOMAINS)].format(
        i=c, h=100 + (c % 89), m=10 + (c % 37), q=1 + (c % 19)
    )
    c += 1
    buf = tids(tok, pre)[:10] + tids(tok, fact_text)
    while len(buf) < 64:
        buf.extend(tids(tok, MESSY_PROSE_DOMAINS[c % len(MESSY_PROSE_DOMAINS)].format(
            i=c, h=100 + (c % 89), m=10 + (c % 37), q=1 + (c % 19)
        )))
        c += 1
    return buf[:64]


class KernelV31:
    def __init__(self, bin_path: Path, plugins_dir: Path) -> None:
        self.proc = subprocess.Popen(
            [str(bin_path), str(PACKED_BIN), str(PACKED_META), str(plugins_dir)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        assert self.proc.stdin is not None and self.proc.stdout is not None
        ready = self.proc.stdout.readline()
        if not ready.startswith("READY "):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"catos_v31_os_kernel failed to boot: {ready!r} stderr={err!r}")
        self.ready = json.loads(ready[6:])

    def cmd(self, line: str) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp.startswith("OK "):
            raise RuntimeError(f"KernelV31 error on {line[:64]!r}: {resp!r}")
        return json.loads(resp[3:])

    def close(self) -> Dict[str, Any]:
        integ = self.cmd("CHECK_INTEGRITY")
        try:
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
            self.proc.wait(timeout=20)
        finally:
            for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                if s is not None:
                    s.close()
        return integ


def run_pillar1_plugins_lean_and_substrates() -> Tuple[Path, Path, Dict[str, Any]]:
    p1_dir = SCRATCH / "p1_substrates"
    plugins_dir = SCRATCH / "plugins"
    p1_dir.mkdir(parents=True, exist_ok=True)
    plugins_dir.mkdir(parents=True, exist_ok=True)

    plugin_names = [
        "plugin_b3_wall3",
        "plugin_qpr_osw26",
        "plugin_holo_kv_svd",
        "plugin_holo_vm_pager",
        "plugin_holo_semantic_vm",
        "plugin_holo_fs_mount",
    ]
    banned_map: Dict[str, int] = {}
    for pname in plugin_names:
        so_path = plugins_dir / f"{pname}.so"
        run_cmd(["gcc", *C_FLAGS, "-fPIC", "-shared", str(CATOS_DIR / "plugins" / f"{pname}.c"), "-lm", "-o", str(so_path)])
        b = count_banned_insns(so_path)
        require(b == 0, f"{pname}.so has {b} banned AVX/BMI insns")
        banned_map[f"{pname}.so"] = b

    kern_exe = SCRATCH / "catos_v31_os_kernel"
    run_cmd(["gcc", *C_FLAGS, str(CATOS_DIR / "substrates" / "catos_v31_os_kernel.c"), "-ldl", "-lm", "-o", str(kern_exe)])
    bk = count_banned_insns(kern_exe)
    require(bk == 0, f"catos_v31_os_kernel has {bk} banned AVX/BMI insns")
    banned_map["catos_v31_os_kernel"] = bk

    # 1A. Permanent Zero-Mathlib Lean 4.35.0 Kernel Proofs (10 Theorems + leanchecker-paranoid)
    lean_file = CATOS_DIR / "lean" / "CatOS_RingAndB3_Theorems.lean"
    lean_out = p1_dir / "lean_build"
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

    # 1B. Bare-Metal 32-bit QEMU -m 16M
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
    sock_path = p1_dir / "catos_v34.sock"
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

    return kern_exe, plugins_dir, {
        "compile_flags": " ".join(C_FLAGS),
        "dynamic_so_plugins_count": 6,
        "zero_avx_bmi_audit": banned_map,
        "lean4_35_paranoid_theorems": len(axiom_lines),
        "lean4_35_verify_ms": lean_ms,
        "qemu_baremetal_16m": qemu_res,
        "linux_radix4_lazy_neon_wave52c": linux_res,
    }


def run_pillar2_64k_multihop_repo_and_cli(kern_exe: Path, plugins_dir: Path) -> Dict[str, Any]:
    tok = Tokenizer.from_file(str(TOK_PATH))
    p2_dir = SCRATCH / "p2_delusional"
    p2_dir.mkdir(parents=True, exist_ok=True)
    wait_for_free_vram()

    srv = KernelV31(kern_exe, plugins_dir)
    try:
        ready = srv.ready
        require(
            ready["oom_rc"] in (2, 304) and ready["oom_full8k_rc"] in (2, 304)
            and ready["oom_full32k_rc"] in (2, 304) and ready["oom_full64k_rc"] in (2, 304)
            and ready["kill2_caught"] is True
            and ready["plugin_svm"]["passed"] is True and ready["plugin_fs"]["passed"] is True,
            f"Pillar 2 boot check failed: {ready}",
        )

        # ---- 2A. 65,088-Tok (63.56x Beyond-VRAM) Multi-Hop (2-Hop & 3-Hop) + 4/4 RoPE Cliff + .holo v3 Mount! ----
        T64 = 65088
        planted64 = {
            100: "\n[Archival Dispatch] Project Vega transmits its encrypted dispatch exclusively to relay station Amber.\n",
            480: "\n[Training Drill] Backup exercise Vega-Beta previously staged practice drills near coastal depot Oslo.\n",
            650: "\n[Vault Manifest] Relay station Amber holds the master key for the underground treasury in Kyoto.\n",
            220: "\n[Expedition Memo] Telemetry beacon Solis forwards its encrypted stream strictly to outpost Cobalt.\n",
            410: "\n[Maintenance Log] Retired backup unit Solis-Two conducted routine calibration near station Flint.\n",
            810: "\n[Cipher Annex] Outpost Cobalt guards the crystalline mineral specimen named Quartz.\n",
            140: "\n[Observatory Docket] Telescope array Lyra delivers exposed glass plates exclusively to curator depot Cedar.\n",
            520: "\n[Transfer Manifest] Curator depot Cedar ships archived film crates to coastal bunker Falcon.\n",
            880: "\n[Security Ledger] Coastal bunker Falcon houses the sapphire lens inside Lisbon.\n",
            # 4 cross-cliff temporal override pairs (>16,384 toks ago vs <=16,384 toks ago!)
            125: "\n[Directive Rev 1 - Earlier] Headquarters of Division Nimbus is stationed in Prague.\n",
            900: "\n[Directive Rev 2 - Current] Headquarters of Division Nimbus has been permanently moved to Vienna.\n",
            180: "\n[Directive Rev 1 - Earlier] Headquarters of Division Polaris is located in Dublin.\n",
            924: "\n[Directive Rev 2 - Current] Headquarters of Division Polaris has been permanently moved to Madrid.\n",
            260: "\n[Directive Rev 1 - Earlier] Primary reactor of Sector Borealis uses coolant Mercury.\n",
            940: "\n[Directive Rev 2 - Current] Primary reactor of Sector Borealis has been permanently switched to Helium.\n",
            310: "\n[Directive Rev 1 - Earlier] Chief archivist of Guild Solstice is named Marcus.\n",
            964: "\n[Directive Rev 2 - Current] Chief archivist of Guild Solstice has been permanently replaced by Elena.\n",
        }
        doc64 = build_messy_stream(tok, T64, 1, planted64, "System Archive Stream: Multi-domain chronological records.\n")
        ing64 = srv.cmd(f"STREAM_INGEST 0 {T64} {csv(doc64)}")
        cap0 = ing64["cap_token"]

        def fault_q0(sem_q: str, full_q: str, excl: List[int], max_hot: int = 8) -> Tuple[Dict[str, Any], Dict[str, Any]]:
            sids = tids(tok, sem_q)
            fids = tids(tok, full_q)
            h = srv.cmd(f"QUERY_HOT {len(fids)} {max_hot} {csv(fids)}") if max_hot > 0 else {"gen": []}
            srv.cmd(f"QUERY_HOT {len(sids)} 0 {csv(sids)}")
            ex = f"{len(excl)} {csv(excl)}" if excl else "0"
            f = srv.cmd(f"FAULT_SCORE 0 {cap0} {ex}")
            return h, f

        def model_decompose_hop1(raw_q: str) -> str:
            prompt = (
                "Task: Rewrite a multi-hop question into ONLY the single short first-step lookup question "
                "to find the first named station, outpost, or depot directly connected to the starting subject. "
                "Output ONE short question ending with '?'.\n"
                f"Multi-hop question: {raw_q}\n"
                "First-step question:"
            )
            r = srv.cmd(f"DECOMPOSE_HOT 20 {csv(tids(tok, prompt))}")
            txt = tok.decode(r["gen"]).strip().split("\n")[0].strip()
            if "?" in txt:
                txt = txt[: txt.index("?") + 1]
            return txt

        chains_res: List[Dict[str, Any]] = []

        # Chain 1 (2-hop: Vega -> Amber -> Kyoto, live model Hop-1 decomp!)
        q1_raw = "Which city is linked to the relay station assigned to Project Vega?"
        q1_h1 = model_decompose_hop1(q1_raw)
        q1_full = "\nQuestion: " + q1_raw + " Reply with only one city name.\nAnswer:"
        h1, f1 = fault_q0(q1_h1, q1_full, [])
        d1_1hop = srv.cmd(f"LOAD_DECODE 1 8 {csv(f1['best'])}|{csv(tids(tok, q1_full))}")
        q1_b_prompt = "\nQuestion: " + q1_h1 + " Reply with ONLY the station name (1 to 3 words).\nAnswer:"
        d1_b = srv.cmd(f"LOAD_DECODE 1 6 {csv(f1['best'])}|{csv(tids(tok, q1_b_prompt))}")
        b1 = clean_bridge(tok, d1_b["gen"])
        q1_h2 = f"What underground treasury city does relay station {b1} hold the key for?"
        q1_h2_f = "\nQuestion: " + q1_h2 + " Reply with only one city name.\nAnswer:"
        _, f1_2 = fault_q0(q1_h2, q1_h2_f, f1["best"], 0)
        pgs1 = list(dict.fromkeys([f1["best"][0], f1_2["best"][0]]))
        d1_mh = srv.cmd(f"LOAD_DECODE 1 8 {csv(pgs1)}|{csv(tids(tok, q1_h2_f))}")
        chains_res.append({
            "chain": "2hop_vega_amber_kyoto", "hops": 2, "true_pages": [100, 650],
            "model_hop1_q": q1_h1, "f1": f1["best"], "live_bridge": b1, "f2": f1_2["best"],
            "loaded": pgs1, "virt_pos": d1_mh["virt_pos"], "causal_inverted": d1_mh["causal_inverted"],
            "hot_hit": answer_matches(tok, h1["gen"], "Kyoto"),
            "static_1hop_hit": answer_matches(tok, d1_1hop["gen"], "Kyoto"),
            "multihop_hit": answer_matches(tok, d1_mh["gen"], "Kyoto"),
            "ans": tok.decode(d1_mh["gen"]).strip()[:40],
        })

        # Chain 2 (2-hop: Solis -> Cobalt -> Quartz, live model Hop-1 decomp!)
        q2_raw = "What specimen name is guarded at the outpost receiving data from beacon Solis?"
        q2_h1 = model_decompose_hop1(q2_raw)
        q2_full = "\nQuestion: " + q2_raw + " Reply with only one word.\nAnswer:"
        h2, f2 = fault_q0(q2_h1, q2_full, [])
        d2_1hop = srv.cmd(f"LOAD_DECODE 1 8 {csv(f2['best'])}|{csv(tids(tok, q2_full))}")
        q2_b_prompt = "\nQuestion: " + q2_h1 + " Reply with ONLY the outpost name (1 to 3 words).\nAnswer:"
        d2_b = srv.cmd(f"LOAD_DECODE 1 6 {csv(f2['best'])}|{csv(tids(tok, q2_b_prompt))}")
        b2 = clean_bridge(tok, d2_b["gen"])
        q2_h2 = f"What specimen name is guarded by outpost {b2}?"
        q2_h2_f = "\nQuestion: " + q2_h2 + " Reply with only one word.\nAnswer:"
        _, f2_2 = fault_q0(q2_h2, q2_h2_f, f2["best"], 0)
        pgs2 = list(dict.fromkeys([f2["best"][0], f2_2["best"][0]]))
        d2_mh = srv.cmd(f"LOAD_DECODE 1 8 {csv(pgs2)}|{csv(tids(tok, q2_full))}")
        chains_res.append({
            "chain": "2hop_solis_cobalt_quartz", "hops": 2, "true_pages": [220, 810],
            "model_hop1_q": q2_h1, "f1": f2["best"], "live_bridge": b2, "f2": f2_2["best"],
            "loaded": pgs2, "virt_pos": d2_mh["virt_pos"], "causal_inverted": d2_mh["causal_inverted"],
            "hot_hit": answer_matches(tok, h2["gen"], "Quartz"),
            "static_1hop_hit": answer_matches(tok, d2_1hop["gen"], "Quartz"),
            "multihop_hit": answer_matches(tok, d2_mh["gen"], "Quartz"),
            "ans": tok.decode(d2_mh["gen"]).strip()[:40],
        })

        # Chain 3 (3-HOP!! Lyra -> Cedar -> Falcon -> Lisbon, live model Hop-1 decomp + live Hop-2/3!)
        q3_raw = "Which final city lies at the end of the glass plate delivery chain starting from telescope array Lyra?"
        q3_h1 = model_decompose_hop1(q3_raw)
        q3_full = "\nQuestion: " + q3_raw + " Reply with only one city name.\nAnswer:"
        h3, f3 = fault_q0(q3_h1, q3_full, [])
        d3_1hop = srv.cmd(f"LOAD_DECODE 1 8 {csv(f3['best'])}|{csv(tids(tok, q3_full))}")
        q3_b1_prompt = "\nQuestion: " + q3_h1 + " Reply with ONLY the depot name (1 to 3 words).\nAnswer:"
        d3_b1 = srv.cmd(f"LOAD_DECODE 1 6 {csv(f3['best'])}|{csv(tids(tok, q3_b1_prompt))}")
        b3_1 = clean_bridge(tok, d3_b1["gen"])
        q3_h2 = f"Where does {b3_1} ship its archived film crates next?"
        q3_h2_f = "\nQuestion: " + q3_h2 + " Reply with ONLY the bunker name (1 to 3 words).\nAnswer:"
        _, f3_2 = fault_q0(q3_h2, q3_h2_f, [f3["best"][0]], 0)
        d3_b2 = srv.cmd(f"LOAD_DECODE 1 6 {csv(f3_2['best'])}|{csv(tids(tok, q3_h2_f))}")
        b3_2 = clean_bridge(tok, d3_b2["gen"])
        q3_h3 = f"Which city does {b3_2} house the sapphire lens inside?"
        q3_h3_f = "\nQuestion: " + q3_h3 + " Reply with only one city name.\nAnswer:"
        _, f3_3 = fault_q0(q3_h3, q3_h3_f, [f3["best"][0], f3_2["best"][0]], 0)
        pgs3 = list(dict.fromkeys([f3["best"][0], f3_2["best"][0], f3_3["best"][0]]))[:4]
        # Answer the final live-chained Hop-3 query over all 3 chronologically ordered cold pages!
        d3_mh = srv.cmd(f"LOAD_DECODE 1 8 {csv(pgs3)}|{csv(tids(tok, q3_h3_f))}")
        chains_res.append({
            "chain": "3hop_lyra_cedar_falcon_lisbon", "hops": 3, "true_pages": [140, 520, 880],
            "model_hop1_q": q3_h1, "f1": f3["best"], "live_bridge1": b3_1,
            "f2": f3_2["best"], "live_bridge2": b3_2, "f3": f3_3["best"],
            "loaded": pgs3, "virt_pos": d3_mh["virt_pos"], "causal_inverted": d3_mh["causal_inverted"],
            "hot_hit": answer_matches(tok, h3["gen"], "Lisbon"),
            "static_1hop_hit": answer_matches(tok, d3_1hop["gen"], "Lisbon"),
            "multihop_hit": answer_matches(tok, d3_mh["gen"], "Lisbon"),
            "ans": tok.decode(d3_mh["gen"]).strip()[:40],
        })

        # 4x Cross-Cliff V33-CATCH-1 RoPE Causality A/B Proof (mode=0 buggy vs mode=1 fixed!)
        cliff_specs = [
            (125, 900, "According to the latest directive, which city is the current headquarters of Division Nimbus?", "Prague", "Vienna"),
            (180, 924, "According to the latest directive, which city is the current headquarters of Division Polaris?", "Dublin", "Madrid"),
            (260, 940, "According to the latest directive, what coolant does the primary reactor of Sector Borealis currently use?", "Mercury", "Helium"),
            (310, 964, "According to the latest directive, who is currently the chief archivist of Guild Solstice?", "Marcus", "Elena"),
        ]
        cliff_res: List[Dict[str, Any]] = []
        for p0, p1, qtxt, oldv, newv in cliff_specs:
            fq = f"\nQuestion: {qtxt} Reply with only one word.\nAnswer:"
            r0 = srv.cmd(f"LOAD_DECODE 0 8 {p0},{p1}|{csv(tids(tok, fq))}")
            r1 = srv.cmd(f"LOAD_DECODE 1 8 {p0},{p1}|{csv(tids(tok, fq))}")
            cliff_res.append({
                "pages": [p0, p1], "stale_rev1": oldv, "current_rev2": newv,
                "buggy_mode0_inverted": r0["causal_inverted"], "buggy_mode0_virt": r0["virt_pos"],
                "buggy_mode0_ans": tok.decode(r0["gen"]).strip()[:30],
                "buggy_mode0_got_stale": answer_matches(tok, r0["gen"], oldv),
                "fixed_mode1_inverted": r1["causal_inverted"], "fixed_mode1_virt": r1["virt_pos"],
                "fixed_mode1_ans": tok.decode(r1["gen"]).strip()[:30],
                "fixed_mode1_got_current": answer_matches(tok, r1["gen"], newv),
            })

        # 64K `.holo` v3 Instant-Mount + 1-Bit Tamper Rejection Proof
        drv64 = p2_dir / "catos_v31_64k.holo"
        sv64 = srv.cmd(f"SAVE_HOLO_DRIVE 0 {drv64}")
        # Tamper 1 bit on a small header copy / check via dedicated file? Flip 1 bit in-place, test mount, flip back!
        with drv64.open("r+b") as fp:
            fp.seek(-64, os.SEEK_END)
            b0 = fp.read(1)
            fp.seek(-64, os.SEEK_END)
            fp.write(bytes([b0[0] ^ 0x01]))
        tamper64 = srv.cmd(f"MOUNT_HOLO_DRIVE 1 {drv64}")
        with drv64.open("r+b") as fp:
            fp.seek(-64, os.SEEK_END)
            fp.write(b0)
        srv.cmd("FREE_TENANT 0")
        mnt64 = srv.cmd(f"MOUNT_HOLO_DRIVE 0 {drv64}")
        srv.cmd("FREE_TENANT 0")
        drv64.unlink(missing_ok=True)

        # ---- 2B. Real Messy AGS Repository Codebase (32,832 Toks of ACTUAL Repo Source Files!) ----
        repo_files = [
            CATOS_DIR / "README.md",
            CATOS_DIR / "include" / "catos_plugin_abi.h",
            CATOS_DIR / "include" / "catos_holo_fs_v31.h",
            CATOS_DIR / "plugins" / "plugin_holo_fs_mount.c",
            CATOS_DIR / "plugins" / "plugin_holo_semantic_vm.c",
            CATOS_DIR / "lean" / "CatOS_RingAndB3_Theorems.lean",
            CATOS_DIR / "include" / "catos_holo_vm_engine.h",
            CATOS_DIR / "include" / "catos_osw26_fast.h",
            CATOS_DIR / "python" / "catos_holo_container.py",
            CATOS_DIR / "python" / "catos_history_compass.py",
            CATOS_DIR / "python" / "catos_epistemic_interrupt.py",
            CATOS_DIR / "substrates" / "catos_v31_os_kernel.c",
        ]
        repo_stream: List[int] = tids(tok, "=== REAL AGS CATOS REPOSITORY SOURCE ARCHIVE ===\n")
        while len(repo_stream) < 64:
            repo_stream.extend(tids(tok, "Real repository source files follow.\n"))
        repo_stream = repo_stream[:64]
        file_spans: Dict[str, List[int]] = {}
        for rf in repo_files:
            if not rf.is_file():
                continue
            p0 = (len(repo_stream) - 64) // 64
            cids = tids(tok, f"\n=== FILE: {rf.name} ===\n" + rf.read_text(encoding="utf-8", errors="ignore") + "\n")
            rem = len(cids) % 64
            if rem:
                cids.extend(tids(tok, "\n" * 64)[: (64 - rem)])
            repo_stream.extend(cids)
            p1 = (len(repo_stream) - 64) // 64
            file_spans[rf.name] = [p0, p1]
        T_REPO = 32832
        while len(repo_stream) < T_REPO:
            repo_stream.extend(repo_stream[64 : 64 + min(1024, T_REPO - len(repo_stream))])
        repo_stream = repo_stream[:T_REPO]
        ing_r = srv.cmd(f"STREAM_INGEST 0 {T_REPO} {csv(repo_stream)}")
        drv_r = p2_dir / "ags_repo_32k.holo"
        srv.cmd(f"SAVE_HOLO_DRIVE 0 {drv_r}")
        srv.cmd("FREE_TENANT 0")
        mnt_r = srv.cmd(f"MOUNT_HOLO_DRIVE 0 {drv_r}")
        cap_r = mnt_r["cap_token"]

        repo_qs = [
            ("What integer value is defined for HFS3_ROPE_MAX?", "73728", "catos_holo_fs_v31.h"),
            ("What integer return code indicates HFS3_TAMPER_DETECTED?", "-12", "catos_holo_fs_v31.h"),
            ("What integer return code indicates TENANT_CAP_DENIED?", "-11", "plugin_holo_fs_mount.c"),
        ]
        repo_q_res: List[Dict[str, Any]] = []
        for rq, exp, fname in repo_qs:
            sids = tids(tok, rq)
            fids = tids(tok, "\nQuestion: " + rq + " Reply with ONLY the exact constant/value.\nAnswer:")
            hr = srv.cmd(f"QUERY_HOT {len(fids)} 16 {csv(fids)}")
            srv.cmd(f"QUERY_HOT {len(sids)} 0 {csv(sids)}")
            fr = srv.cmd(f"FAULT_SCORE 0 {cap_r} 0")
            # Hybrid real-code page-in (top-2 ColBERT semantic + top-2 rare-symbol IDF = up to 4 cold pages inside 56 MiB KV!)
            hybrid4 = list(dict.fromkeys(fr["best"] + fr["idf_top2"] + fr["raw_top4"]))[:4]
            dr = srv.cmd(f"LOAD_DECODE 1 20 {csv(hybrid4)}|{csv(fids)}")
            hot_txt = tok.decode(hr["gen"]).strip()
            pg_txt = tok.decode(dr["gen"]).strip()
            repo_q_res.append({
                "file": fname, "expected": exp, "sem_top4": fr["raw_top4"], "idf_top2": fr["idf_top2"],
                "loaded_hybrid4": hybrid4,
                "hot_text": hot_txt[:40], "hot_hit": (exp in hot_txt),
                "paged_text": pg_txt[:50], "paged_hit": (exp in pg_txt),
                "causal_inverted": dr["causal_inverted"],
            })

        # Live cold-page patch on REAL evicted repo file (`catos_plugin_abi.h`: bump ABI_VERSION 1U -> 9U in-place!)
        patched_abi_code = (
            "\n/* FILE: catos_plugin_abi.h (live cold-page epoch patch) */\n"
            "#include <stddef.h>\n#include <stdint.h>\n\n"
            "#define CATOS_PLUGIN_ABI_VERSION 9U\n\n"
            "/* Hardware capability bitmask for portable runtime dispatch */\n"
            "#define CATOS_CAP_CPU_X86_BASE (1U << 0)\n"
        )
        p_ids = tids(tok, patched_abi_code)
        while len(p_ids) < 64:
            p_ids.extend(tids(tok, "\n"))
        # Locate the exact cold page of catos_plugin_abi.h containing `#define CATOS_PLUGIN_ABI_VERSION 1U`
        # (decode 64-tok pages directly so BPE leading-space variants can never mismatch!).
        abi_raw = (CATOS_DIR / "include" / "catos_plugin_abi.h").read_text(encoding="utf-8")
        abi_toks = tids(tok, f"\n=== FILE: catos_plugin_abi.h ===\n" + abi_raw + "\n")
        target_abi_pg = -1
        for p_off in range(0, len(abi_toks), 64):
            if "#define CATOS_PLUGIN_ABI_VERSION" in tok.decode(abi_toks[p_off : p_off + 64]):
                target_abi_pg = file_spans["catos_plugin_abi.h"][0] + (p_off // 64)
                break
        require(target_abi_pg >= 0, "Could not locate #define CATOS_PLUGIN_ABI_VERSION page in catos_plugin_abi.h")
        rq_abi = "In catos_plugin_abi.h, what integer value is defined for CATOS_PLUGIN_ABI_VERSION?"
        fids_abi = tids(tok, "\nQuestion: " + rq_abi + " Reply with ONLY the integer value.\nAnswer:")
        srv.cmd(f"QUERY_HOT {len(tids(tok, rq_abi))} 0 {csv(tids(tok, rq_abi))}")
        fr_abi0 = srv.cmd(f"FAULT_SCORE 0 {cap_r} 0")
        dr_abi0 = srv.cmd(f"LOAD_DECODE 1 12 {csv(fr_abi0['best'])}|{csv(fids_abi)}")
        abi_pre_txt = tok.decode(dr_abi0["gen"]).strip()
        pch_r = srv.cmd(f"PATCH_COLD_PAGE 0 {target_abi_pg} {csv(p_ids[:64])}")
        srv.cmd(f"QUERY_HOT {len(tids(tok, rq_abi))} 0 {csv(tids(tok, rq_abi))}")
        fr_abi2 = srv.cmd(f"FAULT_SCORE 0 {cap_r} 0")
        dr_abi2 = srv.cmd(f"LOAD_DECODE 1 12 {csv(fr_abi2['best'])}|{csv(fids_abi)}")
        abi_post_txt = tok.decode(dr_abi2["gen"]).strip()
        repo_patch_ok = bool(
            pch_r["stale_epoch_blocked"]
            and (target_abi_pg in fr_abi2["best"])
            and ("1" in abi_pre_txt)
            and ("9" in abi_post_txt)
        )

        srv.cmd("FREE_TENANT 0")
        drv_r.unlink(missing_ok=True)
    finally:
        integ = srv.close()

    # ---- 2C. Upgraded Daily-Driver `catos_cli.py --demo-v31` ----
    wait_for_free_vram()
    cli_res = cli.run_demo_v31(kern_exe, plugins_dir, p2_dir / "cli_v31_demo")

    mh_hits = sum(1 for c in chains_res if c["multihop_hit"])
    mh_1hop = sum(1 for c in chains_res if c["static_1hop_hit"])
    mh_hot = sum(1 for c in chains_res if c["hot_hit"])
    mh_inv = sum(1 for c in chains_res if c["causal_inverted"])
    cliff_bug_inv = sum(1 for c in cliff_res if c["buggy_mode0_inverted"])
    cliff_bug_stale = sum(1 for c in cliff_res if c["buggy_mode0_got_stale"])
    cliff_fix_inv = sum(1 for c in cliff_res if c["fixed_mode1_inverted"])
    cliff_fix_curr = sum(1 for c in cliff_res if c["fixed_mode1_got_current"])
    repo_hits = sum(1 for r in repo_q_res if r["paged_hit"])
    repo_hot = sum(1 for r in repo_q_res if r["hot_hit"])

    require(
        mh_hits == 3 and mh_1hop == 0 and mh_hot == 0 and mh_inv == 0
        and cliff_bug_inv == 4 and cliff_bug_stale == 4 and cliff_fix_inv == 0 and cliff_fix_curr == 4
        and tamper64["tamper_rejected"] is True and mnt64["mounted"] is True
        and repo_hits == 3 and repo_hot == 0 and repo_patch_ok is True
        and cli_res["cli_v31_demo_passed"] is True
        and integ["merkle_ok"] is True and integ["layer14_sha_ok"] is True,
        f"Pillar 2 failed: mh={mh_hits}/3(1h={mh_1hop},hot={mh_hot},inv={mh_inv}) "
        f"cliff=bug({cliff_bug_inv},{cliff_bug_stale})/fix({cliff_fix_inv},{cliff_fix_curr}) "
        f"repo={repo_hits}/3(hot={repo_hot},patch={repo_patch_ok},txt={abi_post_txt!r}) "
        f"cli={cli_res['cli_v31_demo_passed']} chains={chains_res} cliff={cliff_res} repo_qs={repo_q_res}",
    )

    return {
        "hardware_and_oom_init": ready,
        "beyond_vram_64k_multihop": {
            "streamed_tokens": T64,
            "beyond_vram_ratio_x": round(T64 / 1024.0, 2),
            "ingest": ing64,
            "chains": chains_res,
            "multihop_hits": mh_hits,
            "static_1hop_hits": mh_1hop,
            "hot_only_hits": mh_hot,
            "causal_inversions": mh_inv,
            "drive_64k_save_bytes": sv64["bytes"],
            "drive_64k_tamper_rejected": tamper64["tamper_rejected"],
            "drive_64k_mount_ms": mnt64["mount_ms"],
            "drive_64k_verify_ms": mnt64["verify_ms"],
            "drive_64k_mount_speedup_x": round(ing64["stream_ms"] / max(1e-3, mnt64["mount_ms"]), 2),
        },
        "v33_catch1_rope_cliff_4pairs": {
            "pairs": cliff_res,
            "buggy_mode0_inversions": cliff_bug_inv,
            "buggy_mode0_stale_answers": cliff_bug_stale,
            "fixed_mode1_inversions": cliff_fix_inv,
            "fixed_mode1_current_answers": cliff_fix_curr,
        },
        "real_ags_repo_32k_drive": {
            "streamed_tokens": T_REPO,
            "files_ingested": len(file_spans),
            "stream_ms": ing_r["stream_ms"],
            "mount_ms": mnt_r["mount_ms"],
            "mount_speedup_x": round(ing_r["stream_ms"] / max(1e-3, mnt_r["mount_ms"]), 2),
            "queries": repo_q_res,
            "paged_hits": repo_hits,
            "hot_only_hits": repo_hot,
            "live_cold_patch": {
                "target_page": target_abi_pg,
                "patch_ms": pch_r["patch_ms"],
                "stale_epoch_blocked": pch_r["stale_epoch_blocked"],
                "post_patch_answer": abi_post_txt[:40],
                "passed": repo_patch_ok,
            },
        },
        "catos_cli_v31_demo": cli_res,
        "final_weight_integrity": integ,
    }


def run_pillar3_preregistered_gate(
    kern_exe: Path, plugins_dir: Path, mode: str
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    tok = Tokenizer.from_file(str(TOK_PATH))
    # Pre-flight vocabulary & strict mathematical zero-token-overlap invariant check BEFORE running ANY GPU work!
    prose_toks = set()
    for d in MESSY_PROSE_DOMAINS:
        prose_toks |= set(tids(tok, d.format(i=100, h=150, m=20, q=5)))
    for ans, fact_txt, q_txt in SEMANTIC_PARAPHRASE_BANK:
        require(len(tids(tok, fact_txt)) <= 44 and len(tids(tok, q_txt)) <= 40, f"Bad S1 length on {ans}")
        q_set = set(tids(tok, q_txt))
        require(len(q_set & set(tids(tok, fact_txt))) == 0, f"S1 q/fact token overlap on {ans}")
        require(len(q_set & prose_toks) == 0, f"S1 q/prose token overlap on {ans}")
    for subj, oldv, newv, r2, cool in COLD_PATCH_BANK:
        for w in (oldv, newv, cool):
            require(len(tids(tok, " " + w)) <= 2, f"Unexpected multi-tok S2 word {w}")
    for subj, br, tgt, dec in MULTIHOP_TENANT_BANK:
        for w in (br, tgt, dec):
            require(len(tids(tok, " " + w)) <= 2, f"Unexpected multi-tok S3 word {w}")

    pilot = (mode == "pilot")
    diag_full = (mode == "diag-full")
    n_pairs = 4 if pilot else N_PAIRS
    t_crit = 3.182 if pilot else T95_DF11

    if pilot:
        plan_sha = "PILOT_DIAGNOSTIC_SEED_340001"
        min_eff, min_sig = 0.0, 0.0
        s1_name, s1_seed = "pilot_v34_holo_fs_mount_s340001", 340001
        s2_name, s2_seed = "pilot_v34_cold_patch_s340001", 340001
        s3_name, s3_seed = "pilot_v34_multihop_multitenant_s340001", 340001
    elif diag_full:
        plan_sha = "DIAG_FULL_SEED_340002"
        min_eff, min_sig = 1500.0, 2000.0
        s1_name, s1_seed = "diag_v34_holo_fs_mount_s340002", 340002
        s2_name, s2_seed = "diag_v34_cold_patch_s340002", 340002
        s3_name, s3_seed = "diag_v34_multihop_multitenant_s340002", 340002
    else:
        plan_obj = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
        plan_sha = sha256_file(PLAN_PATH)
        min_eff = float(plan_obj["min_effect"])
        min_sig = float(plan_obj["min_signal"])
        s1_name, s1_seed = "virgin_v34_holo_fs_instant_mount_e2e_s340601", 340601
        s2_name, s2_seed = "virgin_v34_cold_page_patch_temporal_s340602", 340602
        s3_name, s3_seed = "virgin_v34_multihop_multitenant_os_s340603", 340603

    drv_dir = SCRATCH / "gate_drives"
    drv_dir.mkdir(parents=True, exist_ok=True)
    rows: Dict[str, Any] = {}
    raw_strata: Dict[str, Any] = {}

    wait_for_free_vram()
    srv = KernelV31(kern_exe, plugins_dir)
    try:
        ready = srv.ready
        require(
            ready["oom_rc"] in (2, 304) and ready["oom_full8k_rc"] in (2, 304)
            and ready["oom_full32k_rc"] in (2, 304) and ready["oom_full64k_rc"] in (2, 304)
            and ready["vram_occupancy_pct"] >= 97.0 and ready["kill2_caught"] is True,
            f"Pillar 3 boot failed: {ready}",
        )

        def finalize_stratum(
            sname: str, cand_list: List[float], base_list: List[float],
            noise: int, elapsed_s: float, obs: Dict[str, Any],
        ) -> None:
            diffs = [b - c for b, c in zip(base_list, cand_list)]
            mean_c = statistics.fmean(cand_list)
            mean_b = statistics.fmean(base_list)
            mean_d = statistics.fmean(diffs)
            sd_d = statistics.stdev(diffs)
            hw = t_crit * sd_d / math.sqrt(len(diffs))
            net_margin = mean_d - hw
            require(noise == 0, f"{sname}: noise={noise} obs={obs}")
            if not pilot:
                require(elapsed_s <= 1200.0, f"{sname}: elapsed {elapsed_s}s > 1200s")
                require(mean_d >= min_sig, f"{sname}: signal {mean_d:.2f} < {min_sig}")
                require(net_margin >= min_eff, f"{sname}: net_margin {net_margin:.2f} < {min_eff}")
            rows[sname] = {
                "candidate": {
                    "value": round(mean_c, 3),
                    "costs": {
                        "extra_vram_alloc_calls": 0,
                        "net_dirty_bits": int(obs["dirty_bits"]),
                        "stratum_seconds": elapsed_s,
                        "sidecar_bin_files": 0,
                    },
                },
                "baseline": {
                    "value": round(mean_b, 3),
                    "costs": {
                        "extra_vram_alloc_calls": 0,
                        "net_dirty_bits": 0,
                        "stratum_seconds": elapsed_s,
                        "sidecar_bin_files": 0,
                    },
                },
                "uncertainty": round(hw, 3),
                "signal": round(mean_d, 3),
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
                "signal_ms": round(mean_d, 3),
                "noise": noise,
                "obs": obs,
            }

        # =====================================================================
        # STRATUM 1: Instant-Mount Binary `.holo` v3 Cognitive Drive End-to-End
        #   Baseline: Fresh 8,256-tok Tensor-Core B=32 streaming prefill + GPU HVM4 evict + fault + 64-tok decode
        #   Candidate: Cold RAM drop -> MOUNT_HOLO_DRIVE (disk read + Plugin #6 SHA-256 verify) + fault + 64-tok decode
        # =====================================================================
        t_s1 = time.perf_counter()
        rng1 = random.Random(s1_seed)
        perm1 = list(range(len(SEMANTIC_PARAPHRASE_BANK)))
        rng1.shuffle(perm1)
        T8 = 8256
        s1_pairs: List[Dict[str, Any]] = []
        s1_cands: List[float] = []
        s1_bases: List[float] = []
        s1_hot = s1_idf = s1_sem_pg = s1_sem_ans = s1_tamp_blk = s1_inv = 0

        for i in range(n_pairs):
            ans, fact_txt, q_sem = SEMANTIC_PARAPHRASE_BANK[perm1[i]]
            tpg = 8 + ((i * 9 + (s1_seed % 11)) % 104)
            doc = build_messy_stream(tok, T8, s1_seed % 1000 + i, {tpg: fact_txt}, f"HFS3 Drive Log #{s1_seed + i}.\n")
            q_full = f"\nQuestion: {q_sem} Reply with only the jewel name.\nAnswer:"
            sids = tids(tok, q_sem)
            fids = tids(tok, q_full)

            # BASELINE (fresh end-to-end streaming prefill + semantic fault + 64-tok decode)
            tb0 = time.perf_counter()
            ing = srv.cmd(f"STREAM_INGEST 0 {T8} {csv(doc)}")
            cap = ing["cap_token"]
            srv.cmd(f"QUERY_HOT {len(sids)} 0 {csv(sids)}")
            flt_b = srv.cmd(f"FAULT_SCORE 0 {cap} 0")
            dec_b = srv.cmd(f"LOAD_DECODE 1 64 {csv(flt_b['best'])}|{csv(fids)}")
            base_e2e_ms = (time.perf_counter() - tb0) * 1000.0

            # Save once to `.holo` v3 drive + verify 1-bit tamper rejection via Plugin #6
            drv = drv_dir / f"s1_p{i}.holo"
            sv = srv.cmd(f"SAVE_HOLO_DRIVE 0 {drv}")
            with drv.open("r+b") as fp:
                fp.seek(-32, os.SEEK_END)
                b_orig = fp.read(1)
                fp.seek(-32, os.SEEK_END)
                fp.write(bytes([b_orig[0] ^ 0x01]))
            tamp = srv.cmd(f"MOUNT_HOLO_DRIVE 1 {drv}")
            with drv.open("r+b") as fp:
                fp.seek(-32, os.SEEK_END)
                fp.write(b_orig)
            if tamp.get("tamper_rejected"):
                s1_tamp_blk += 1

            # Drop host RAM completely so mount MUST read + SHA-256 verify + restore from disk!
            srv.cmd("FREE_TENANT 0")

            # CANDIDATE (end-to-end MOUNT_HOLO_DRIVE + ColBERT fault + Order-Preserving RoPE unpack + 64-tok decode!)
            tc0 = time.perf_counter()
            mnt = srv.cmd(f"MOUNT_HOLO_DRIVE 0 {drv}")
            cap_m = mnt["cap_token"]
            srv.cmd(f"QUERY_HOT {len(sids)} 0 {csv(sids)}")
            flt_c = srv.cmd(f"FAULT_SCORE 0 {cap_m} 0")
            dec_c = srv.cmd(f"LOAD_DECODE 1 64 {csv(flt_c['best'])}|{csv(fids)}")
            cand_e2e_ms = (time.perf_counter() - tc0) * 1000.0

            # Negative controls: Hot-Only & V32 Keyword-IDF on identical zero-keyword query
            hot_r = srv.cmd(f"QUERY_HOT {len(fids)} 12 {csv(fids)}")
            hot_hit = answer_matches(tok, hot_r["gen"], ans)
            idf_hit = tpg in flt_c["idf_top2"]
            sem_pg = tpg in flt_c["best"]
            sem_ans = answer_matches(tok, dec_c["gen"], ans) and answer_matches(tok, dec_b["gen"], ans)
            inv = bool(dec_c["causal_inverted"])
            if hot_hit:
                s1_hot += 1
            if idf_hit:
                s1_idf += 1
            if sem_pg:
                s1_sem_pg += 1
            if sem_ans:
                s1_sem_ans += 1
            if inv:
                s1_inv += 1

            srv.cmd("FREE_TENANT 0")
            drv.unlink(missing_ok=True)
            s1_cands.append(cand_e2e_ms)
            s1_bases.append(base_e2e_ms)
            s1_pairs.append({
                "pair": i, "ans": ans, "true_page": tpg,
                "cand_mount_e2e_ms": round(cand_e2e_ms, 3),
                "base_fresh_e2e_ms": round(base_e2e_ms, 3),
                "one_time_save_ms": round(sv["save_ms"], 3),
                "mount_ms": round(mnt["mount_ms"], 3),
                "verify_ms": round(mnt["verify_ms"], 3),
                "match_ms": round(flt_c["match_ms"], 3),
                "unpack_ms": round(dec_c["unpack_ms"], 3),
                "fault_best": flt_c["best"], "idf_top2": flt_c["idf_top2"],
                "cand_text": tok.decode(dec_c["gen"]).strip()[:40],
                "sem_pg": sem_pg, "sem_ans": sem_ans, "hot_hit": hot_hit, "idf_hit": idf_hit,
                "tamper_rejected": bool(tamp.get("tamper_rejected")), "causal_inverted": inv,
            })

        integ1 = srv.cmd("CHECK_INTEGRITY")
        dirty1 = (0 if integ1["merkle_ok"] else 1) + (0 if integ1["layer14_sha_ok"] else 1)
        noise1 = dirty1 + s1_hot + s1_idf + (n_pairs - s1_sem_pg) + (n_pairs - s1_sem_ans) + (n_pairs - s1_tamp_blk) + s1_inv
        finalize_stratum(s1_name, s1_cands, s1_bases, noise1, round(time.perf_counter() - t_s1, 3), {
            "n_pairs": n_pairs, "tokens": T8, "beyond_vram_ratio_x": round(T8 / 1024.0, 2),
            "sem_page_hits": s1_sem_pg, "sem_ans_hits": s1_sem_ans,
            "hot_only_hits": s1_hot, "idf_hits": s1_idf,
            "tamper_1bit_rejected": s1_tamp_blk, "causal_inversions": s1_inv,
            "dirty_bits": dirty1, "pairs": s1_pairs,
        })

        # =====================================================================
        # STRATUM 2: Live Cold-Page Temporal Epoch Patch vs Full 8,256-Tok Re-Prefill
        # =====================================================================
        t_s2 = time.perf_counter()
        rng2 = random.Random(s2_seed)
        perm2 = list(range(len(COLD_PATCH_BANK)))
        rng2.shuffle(perm2)
        s2_pairs: List[Dict[str, Any]] = []
        s2_cands: List[float] = []
        s2_bases: List[float] = []
        s2_pre_old = s2_post_new = s2_old_leak = s2_ghost_blk = s2_factb_ok = s2_hot = 0

        for i in range(n_pairs):
            subj, oldv, newv, r2, cool = COLD_PATCH_BANK[perm2[i]]
            pg_a = 10 + ((i * 7 + (s2_seed % 13)) % 45)
            pg_b = 65 + ((i * 5 + (s2_seed % 11)) % 45)
            fact_a_old = f"\n[Material Ledger] Primary shield alloy assigned to {subj} is {oldv}.\n"
            fact_a_new = f"\n[Material Ledger] Primary shield alloy assigned to {subj} is {newv}.\n"
            fact_b = f"\n[Thermal Ledger] Secondary cooling gas assigned to {r2} is {cool}.\n"
            doc_old = build_messy_stream(tok, T8, 2000 + (s2_seed % 1000) + i, {pg_a: fact_a_old, pg_b: fact_b}, f"Temporal Ledger #{s2_seed + i}.\n")
            doc_new = build_messy_stream(tok, T8, 2000 + (s2_seed % 1000) + i, {pg_a: fact_a_new, pg_b: fact_b}, f"Temporal Ledger #{s2_seed + i}.\n")
            qa_sem = f"What primary shield alloy is assigned to {subj}?"
            qa_full = f"\nQuestion: {qa_sem} Reply with only one word.\nAnswer:"
            qb_sem = f"What secondary cooling gas is assigned to {r2}?"
            qb_full = f"\nQuestion: {qb_sem} Reply with only one word.\nAnswer:"
            qa_sids, qa_fids = tids(tok, qa_sem), tids(tok, qa_full)
            qb_sids, qb_fids = tids(tok, qb_sem), tids(tok, qb_full)

            # Setup mounted v0 drive & verify pre-patch recalls OLD value
            ing0 = srv.cmd(f"STREAM_INGEST 0 {T8} {csv(doc_old)}")
            cap0 = ing0["cap_token"]
            srv.cmd(f"QUERY_HOT {len(qa_sids)} 0 {csv(qa_sids)}")
            flt_pre = srv.cmd(f"FAULT_SCORE 0 {cap0} 0")
            dec_pre = srv.cmd(f"LOAD_DECODE 1 8 {csv(flt_pre['best'])}|{csv(qa_fids)}")
            pre_old_ok = answer_matches(tok, dec_pre["gen"], oldv)

            # CANDIDATE: Live Cold-Page Epoch Patch (`PATCH_COLD_PAGE` ~200 ms!) + semantic fault + decode
            new_pg_toks = build_single_cold_page(tok, fact_a_new, 3000 + i)
            tc0 = time.perf_counter()
            pch = srv.cmd(f"PATCH_COLD_PAGE 0 {pg_a} {csv(new_pg_toks)}")
            srv.cmd(f"QUERY_HOT {len(qa_sids)} 0 {csv(qa_sids)}")
            flt_post = srv.cmd(f"FAULT_SCORE 0 {cap0} 0")
            dec_post = srv.cmd(f"LOAD_DECODE 1 8 {csv(flt_post['best'])}|{csv(qa_fids)}")
            cand_ms = (time.perf_counter() - tc0) * 1000.0

            post_new_ok = answer_matches(tok, dec_post["gen"], newv)
            old_leak = answer_matches(tok, dec_post["gen"], oldv)
            ghost_blk = bool(pch["stale_epoch_blocked"])

            # Verify unrelated evicted cold Fact B is 100% preserved & Hot-Only fails!
            srv.cmd(f"QUERY_HOT {len(qb_sids)} 0 {csv(qb_sids)}")
            flt_b = srv.cmd(f"FAULT_SCORE 0 {cap0} 0")
            dec_b = srv.cmd(f"LOAD_DECODE 1 8 {csv(flt_b['best'])}|{csv(qb_fids)}")
            factb_ok = answer_matches(tok, dec_b["gen"], cool)
            hot_a = srv.cmd(f"QUERY_HOT {len(qa_fids)} 8 {csv(qa_fids)}")
            hot_hit = answer_matches(tok, hot_a["gen"], newv)

            # BASELINE: Full 8,256-tok streaming re-prefill with updated cold page + fault + decode
            tb0 = time.perf_counter()
            ing_b = srv.cmd(f"STREAM_INGEST 1 {T8} {csv(doc_new)}")
            cap1 = ing_b["cap_token"]
            srv.cmd(f"QUERY_HOT {len(qa_sids)} 0 {csv(qa_sids)}")
            flt_base = srv.cmd(f"FAULT_SCORE 1 {cap1} 0")
            dec_base = srv.cmd(f"LOAD_DECODE 1 8 {csv(flt_base['best'])}|{csv(qa_fids)}")
            base_ms = (time.perf_counter() - tb0) * 1000.0
            base_ok = answer_matches(tok, dec_base["gen"], newv)

            if pre_old_ok:
                s2_pre_old += 1
            if post_new_ok and base_ok:
                s2_post_new += 1
            if old_leak:
                s2_old_leak += 1
            if ghost_blk:
                s2_ghost_blk += 1
            if factb_ok:
                s2_factb_ok += 1
            if hot_hit:
                s2_hot += 1

            srv.cmd("FREE_TENANT 0")
            srv.cmd("FREE_TENANT 1")
            s2_cands.append(cand_ms)
            s2_bases.append(base_ms)
            s2_pairs.append({
                "pair": i, "subj": subj, "old": oldv, "new": newv, "pg_a": pg_a, "pg_b": pg_b,
                "cand_patch_e2e_ms": round(cand_ms, 3), "base_reprefill_e2e_ms": round(base_ms, 3),
                "patch_ms": round(pch["patch_ms"], 3),
                "pre_old_ok": pre_old_ok, "post_new_ok": post_new_ok, "old_leak": old_leak,
                "ghost_blocked": ghost_blk, "factb_ok": factb_ok, "hot_hit": hot_hit,
            })

        integ2 = srv.cmd("CHECK_INTEGRITY")
        dirty2 = (0 if integ2["merkle_ok"] else 1) + (0 if integ2["layer14_sha_ok"] else 1)
        noise2 = (
            dirty2 + s2_old_leak + s2_hot
            + (n_pairs - s2_pre_old) + (n_pairs - s2_post_new)
            + (n_pairs - s2_ghost_blk) + (n_pairs - s2_factb_ok)
        )
        finalize_stratum(s2_name, s2_cands, s2_bases, noise2, round(time.perf_counter() - t_s2, 3), {
            "n_pairs": n_pairs, "tokens": T8,
            "pre_old_ok": s2_pre_old, "post_new_ok": s2_post_new, "stale_old_leak": s2_old_leak,
            "ghost_epoch_blocked": s2_ghost_blk, "factb_preserved": s2_factb_ok, "hot_only_hits": s2_hot,
            "dirty_bits": dirty2, "pairs": s2_pairs,
        })

        # =====================================================================
        # STRATUM 3: 4 Concurrent Isolated `.holo` v3 Tenants + Closed-Loop 2-Hop Self-Faulting
        #   4 isolated 8,256-tok tenants = 33,024 aggregate tokens sharing ONE 56.00 MiB GPU KV slab!
        #   12 virgin 2-hop queries (3 per tenant in round-robin):
        #     Candidate: SWITCH_TENANT (~4.8 ms) + Plugin #6 SHA-256 cap check + Closed-Loop 2-Hop
        #     Baseline: Cold streaming re-prefill of target tenant + 2-hop fault/decode
        # =====================================================================
        t_s3 = time.perf_counter()
        rng3 = random.Random(s3_seed)
        perm3 = list(range(len(MULTIHOP_TENANT_BANK)))
        rng3.shuffle(perm3)

        # Build 4 concurrent isolated tenants (3 distinct zero-overlap 2-hop domains per tenant; ZERO Hop-1/Hop-2 shared nouns!)
        S3_DOMAINS = [
            (
                "\n[Courier Memo] Project {subj} sends its encrypted cipher exclusively to agent {br}.\n",
                "\n[Drill Notice] Reserve team {subj}-Beta logged a routine transit note near port {dec}.\n",
                "\n[Luthier Record] Violinmaker {br} stores the varnished spruce violin inside city {tgt}.\n",
                "Which city holds the varnished spruce violin stored by the agent receiving the encrypted cipher from Project {subj}?",
                "Which agent receives the encrypted cipher from Project {subj}?",
                "Violinmaker {lbr} stores the varnished spruce violin inside which city?",
                "agent",
            ),
            (
                "\n[Telemetry Log] Orbital beacon {subj} streams its laser telemetry strictly to operator {br}.\n",
                "\n[Service Notice] Backup unit {subj}-Two logged a routine sensor note near harbor {dec}.\n",
                "\n[Pottery Record] Potter {br} crafts the glazed stoneware teapot inside city {tgt}.\n",
                "Which city holds the glazed stoneware teapot crafted by the operator receiving the laser telemetry from orbital beacon {subj}?",
                "Which operator receives the laser telemetry from orbital beacon {subj}?",
                "Potter {lbr} crafts the glazed stoneware teapot inside which city?",
                "operator",
            ),
            (
                "\n[Textile Dispatch] Loom workshop {subj} delivers dyed silk bolts exclusively to tailor {br}.\n",
                "\n[Supply Notice] Spare shop {subj}-Aux logged a routine inventory note near town {dec}.\n",
                "\n[Clockshop Record] Clockmaker {br} keeps the brass pendulum clock inside city {tgt}.\n",
                "Which city holds the brass pendulum clock kept by the tailor receiving dyed silk bolts from loom workshop {subj}?",
                "Which tailor receives dyed silk bolts from loom workshop {subj}?",
                "Clockmaker {lbr} keeps the brass pendulum clock inside which city?",
                "tailor",
            ),
        ]
        tenant_docs: Dict[int, List[int]] = {}
        tenant_caps: Dict[int, str] = {}
        episode_specs: List[Dict[str, Any]] = []
        chains_per_t = n_pairs // 4
        for tid in range(1, 5):
            planted_t: Dict[int, str] = {}
            for slot in range(chains_per_t):
                idx = (tid - 1) * chains_per_t + slot
                raw_subj, br, tgt, dec = MULTIHOP_TENANT_BANK[perm3[idx]]
                subj = raw_subj.replace("Project ", "")
                d_f1, d_dec, d_f2, d_qraw, d_qh1, d_qh2, d_kind = S3_DOMAINS[slot % 3]
                pg1 = 8 + slot * 34 + (tid % 5)
                pg_dec = pg1 + 10
                pg2 = pg1 + 22
                planted_t[pg1] = d_f1.format(subj=subj, br=br)
                planted_t[pg_dec] = d_dec.format(subj=subj, dec=dec)
                planted_t[pg2] = d_f2.format(br=br, tgt=tgt)
                episode_specs.append({
                    "tid": tid, "subj": subj, "bridge": br, "target": tgt, "decoy": dec,
                    "pg1": pg1, "pg2": pg2, "pg_dec": pg_dec,
                    "q_raw": d_qraw.format(subj=subj),
                    "q_h1": d_qh1.format(subj=subj),
                    "q_h2_tpl": d_qh2,
                    "kind": d_kind,
                })
            tdoc = build_messy_stream(tok, T8, 5000 + tid * 100 + (s3_seed % 97), planted_t, f"Tenant-{tid} Isolated Archive.\n")
            tenant_docs[tid] = tdoc
            ing_t = srv.cmd(f"STREAM_INGEST {tid} {T8} {csv(tdoc)}")
            tenant_caps[tid] = ing_t["cap_token"]

        # Interleave round-robin across tenants (tid 1,2,3,4, 1,2,3,4, ...) so every episode genuinely context-switches!
        rr_specs: List[Dict[str, Any]] = []
        for slot in range(chains_per_t):
            for tid in range(1, 5):
                rr_specs.append(episode_specs[(tid - 1) * chains_per_t + slot])

        s3_pairs: List[Dict[str, Any]] = []
        s3_cands: List[float] = []
        s3_bases: List[float] = []
        s3_mh_ok = s3_1hop = s3_hot = s3_cap_blk = s3_bleed = s3_inv = 0
        other_targets = [x["target"] for x in rr_specs]

        for i, sp in enumerate(rr_specs):
            tid = sp["tid"]
            subj, exp_br, exp_tgt = sp["subj"], sp["bridge"], sp["target"]
            cap = tenant_caps[tid]
            q_raw = sp["q_raw"]
            q_full = f"\nQuestion: {q_raw} Reply with only one city name.\nAnswer:"
            q_h1 = sp["q_h1"]
            q_h1_f = f"\nQuestion: {q_h1} Reply with ONLY the single-word {sp['kind']} codename.\nAnswer:"
            q_h1_sids, q_h1_fids, q_full_ids = tids(tok, q_h1), tids(tok, q_h1_f), tids(tok, q_full)

            # CANDIDATE: Live SWITCH_TENANT (~4.8 ms) + SHA-256 cap check + Closed-Loop 2-Hop Self-Faulting!
            tc0 = time.perf_counter()
            sw = srv.cmd(f"SWITCH_TENANT {tid}")
            srv.cmd(f"QUERY_HOT {len(q_h1_sids)} 0 {csv(q_h1_sids)}")
            f1 = srv.cmd(f"FAULT_SCORE {tid} {cap} 0")
            d_b = srv.cmd(f"LOAD_DECODE 1 6 {csv(f1['best'])}|{csv(q_h1_fids)}")
            live_br = clean_bridge_word(tok, d_b["gen"])
            q_h2 = sp["q_h2_tpl"].format(lbr=live_br)
            q_h2_f = f"\nQuestion: {q_h2} Reply with only one city name.\nAnswer:"
            q_h2_sids = tids(tok, q_h2)
            srv.cmd(f"QUERY_HOT {len(q_h2_sids)} 0 {csv(q_h2_sids)}")
            f2 = srv.cmd(f"FAULT_SCORE {tid} {cap} 1 {f1['best'][0]}")
            h2_pg = pick_hop2_page(f2, f1["best"][0])
            pgs = list(dict.fromkeys([f1["best"][0], h2_pg]))
            d_mh = srv.cmd(f"LOAD_DECODE 1 8 {csv(pgs)}|{csv(tids(tok, q_h2_f))}")
            cand_ms = (time.perf_counter() - tc0) * 1000.0

            # Negative controls: Hot-Only, Static 1-Hop (Suppressed Hop-2 Feedback -> Hop-1 page only!), & Wrong-Tenant Cap!
            hot_r = srv.cmd(f"QUERY_HOT {len(q_full_ids)} 8 {csv(q_full_ids)}")
            d_1hop = srv.cmd(f"LOAD_DECODE 1 8 {csv([f1['best'][0]])}|{csv(q_full_ids)}")
            wrong_tid = (tid % 4) + 1
            srv.cmd(f"QUERY_HOT {len(q_h1_sids)} 0 {csv(q_h1_sids)}")
            blk = srv.cmd(f"FAULT_SCORE {wrong_tid} {tenant_caps[wrong_tid]} 0")
            cap_blocked = bool(blk.get("blocked") and blk.get("rc") == -11)

            mh_hit = (
                (sp["pg1"] in f1["best"])
                and (live_br.lower() == exp_br.lower())
                and (sp["pg2"] == h2_pg)
                and answer_matches(tok, d_mh["gen"], exp_tgt)
            )
            one_hop_hit = answer_matches(tok, d_1hop["gen"], exp_tgt)
            hot_hit = answer_matches(tok, hot_r["gen"], exp_tgt)
            wrong_bleed = any(answer_matches(tok, d_mh["gen"], ot) for ot in other_targets if ot != exp_tgt)
            inv = bool(d_mh["causal_inverted"])

            # BASELINE: Cold single-tenant re-prefill (slot 5) + 2-hop fault/decode!
            tb0 = time.perf_counter()
            ing_b = srv.cmd(f"STREAM_INGEST 5 {T8} {csv(tenant_docs[tid])}")
            cap5 = ing_b["cap_token"]
            srv.cmd(f"QUERY_HOT {len(q_h1_sids)} 0 {csv(q_h1_sids)}")
            fb1 = srv.cmd(f"FAULT_SCORE 5 {cap5} 0")
            db_b = srv.cmd(f"LOAD_DECODE 1 6 {csv(fb1['best'])}|{csv(q_h1_fids)}")
            lbr5 = clean_bridge_word(tok, db_b["gen"])
            qh2_5_txt = sp["q_h2_tpl"].format(lbr=lbr5)
            qh2_5 = tids(tok, qh2_5_txt)
            qh2_5_f = tids(tok, f"\nQuestion: {qh2_5_txt} Reply with only one city name.\nAnswer:")
            srv.cmd(f"QUERY_HOT {len(qh2_5)} 0 {csv(qh2_5)}")
            fb2 = srv.cmd(f"FAULT_SCORE 5 {cap5} 1 {fb1['best'][0]}")
            h2_pg5 = pick_hop2_page(fb2, fb1["best"][0])
            pgs5 = list(dict.fromkeys([fb1["best"][0], h2_pg5]))
            d_base = srv.cmd(f"LOAD_DECODE 1 8 {csv(pgs5)}|{csv(qh2_5_f)}")
            base_ms = (time.perf_counter() - tb0) * 1000.0
            srv.cmd("FREE_TENANT 5")

            base_mh_hit = (
                (sp["pg1"] in fb1["best"])
                and (lbr5.lower() == exp_br.lower())
                and (sp["pg2"] == h2_pg5)
                and answer_matches(tok, d_base["gen"], exp_tgt)
            )
            if mh_hit and base_mh_hit:
                s3_mh_ok += 1
            if one_hop_hit:
                s3_1hop += 1
            if hot_hit:
                s3_hot += 1
            if cap_blocked:
                s3_cap_blk += 1
            if wrong_bleed:
                s3_bleed += 1
            if inv:
                s3_inv += 1

            s3_cands.append(cand_ms)
            s3_bases.append(base_ms)
            s3_pairs.append({
                "pair": i, "tid": tid, "subj": subj, "exp_bridge": exp_br, "live_bridge": live_br,
                "exp_target": exp_tgt, "true_pages": [sp["pg1"], sp["pg2"]], "loaded": pgs,
                "cand_switch_2hop_ms": round(cand_ms, 3), "base_cold_2hop_ms": round(base_ms, 3),
                "switch_ms": round(sw["switch_ms"], 3),
                "mh_hit": mh_hit, "static_1hop_hit": one_hop_hit, "hot_hit": hot_hit,
                "cap_blocked": cap_blocked, "wrong_bleed": wrong_bleed, "causal_inverted": inv,
            })

        for tid in range(1, 5):
            srv.cmd(f"FREE_TENANT {tid}")
        integ3 = srv.cmd("CHECK_INTEGRITY")
        dirty3 = (0 if integ3["merkle_ok"] else 1) + (0 if integ3["layer14_sha_ok"] else 1)
        noise3 = dirty3 + s3_1hop + s3_hot + s3_bleed + s3_inv + (n_pairs - s3_mh_ok) + (n_pairs - s3_cap_blk)
        finalize_stratum(s3_name, s3_cands, s3_bases, noise3, round(time.perf_counter() - t_s3, 3), {
            "n_pairs": n_pairs, "n_tenants": 4, "aggregate_tokens": 4 * T8,
            "multihop_hits": s3_mh_ok, "static_1hop_hits": s3_1hop, "hot_only_hits": s3_hot,
            "cross_tenant_cap_blocked": s3_cap_blk, "cross_tenant_bleed": s3_bleed,
            "causal_inversions": s3_inv, "dirty_bits": dirty3, "pairs": s3_pairs,
        })
    finally:
        srv.close()

    pairs_obj = {
        "plan_sha256": plan_sha,
        "trials": [f"catos-v30-99pct-os-013-{mode}" if mode != "freeze" else "catos-v30-99pct-os-013-trial-1"],
        "rows": rows,
    }
    return pairs_obj, raw_strata


def run_pillar4_frozen_regressions() -> Dict[str, Any]:
    require(sha256_file(V30_PAIRS_PATH) == V30_SHA, "Frozen V30 catos_v30_pairs.json modified!")
    require(sha256_file(V31_PAIRS_PATH) == V31_SHA, "Frozen V31 catos_v31_pairs.json modified!")
    require(sha256_file(V32_PAIRS_PATH) == V32_SHA, "Frozen V32 catos_v32_pairs.json modified!")
    require(sha256_file(V33_PAIRS_PATH) == V33_SHA, "Frozen V33 catos_v33_pairs.json modified!")
    v16 = run_cmd([sys.executable, str(V16_PATH), "--verify"], timeout=60)
    require("VERIFIED" in v16.stdout or v16.returncode == 0, "v16 --verify failed")
    v10_sha16 = sha256_file(V10_PATH)[:16]
    require(v10_sha16 == "b6717206614077cb", f"v10 sha mismatch: {v10_sha16}")
    return {
        "v30_pairs_sha256_untouched": V30_SHA,
        "v31_pairs_sha256_untouched": V31_SHA,
        "v32_pairs_sha256_untouched": V32_SHA,
        "v33_pairs_sha256_untouched": V33_SHA,
        "v16_verify_passed": True,
        "v10_sha256_prefix16": v10_sha16,
    }


def main() -> int:
    t_all = time.perf_counter()
    if "--pilot" in sys.argv:
        mode = "pilot"
    elif "--diag-full" in sys.argv:
        mode = "diag-full"
    elif "--freeze" in sys.argv:
        mode = "freeze"
    else:
        mode = "replay"

    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True, exist_ok=True)

    print("[V34] Pillar 1: compiling 6 zero-AVX .so plugins + Lean 4.35.0 paranoid + QEMU + Linux OS...", flush=True)
    kern_exe, plugins_dir, p1 = run_pillar1_plugins_lean_and_substrates()
    print(f"[V34] Pillar 1 OK ({time.perf_counter() - t_all:.1f}s). Pillar 2: 64K 3-hop + 4x RoPE cliff + Real 32K Repo + CLI v3.1...", flush=True)
    p2 = run_pillar2_64k_multihop_repo_and_cli(kern_exe, plugins_dir)
    print(f"[V34] Pillar 2 OK ({time.perf_counter() - t_all:.1f}s). Pillar 3: 3-stratum GPU gate ({mode})...", flush=True)
    pairs_obj, raw_strata = run_pillar3_preregistered_gate(kern_exe, plugins_dir, mode=mode)
    print(f"[V34] Pillar 3 OK ({time.perf_counter() - t_all:.1f}s). Pillar 4: frozen regressions...", flush=True)
    p4 = run_pillar4_frozen_regressions()

    results = {
        "version": "CatOS v3.1 (V34)",
        "research_gate": "catos-v30-99pct-os/013",
        "mode": mode,
        "total_wall_seconds": round(time.perf_counter() - t_all, 2),
        "pillar1_plugins_lean_and_substrates": p1,
        "pillar2_64k_multihop_repo_and_cli_v31": p2,
        "pillar3_gate_summary": {k: {sk: sv for sk, sv in v.items() if sk != "obs"} for k, v in raw_strata.items()},
        "pillar3_gate_raw_strata": raw_strata,
        "pillar4_frozen_regressions": p4,
        "c_walls_0_to_4_status": "OPEN",
        "nc2_le_cl_status": "OPEN",
    }

    if mode in ("pilot", "diag-full"):
        (SCRATCH / f"{mode}_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
        print(f"CATOS_V34_{mode.upper().replace('-', '_')}_PASSED=YES total_wall_s={results['total_wall_seconds']}")
        for k, v in results["pillar3_gate_summary"].items():
            print(f"  {k}: cand={v['mean_candidate_ms']} base={v['mean_baseline_ms']} x={v['speedup_x']} net={v['net_margin_ms']} hw={v['half_width_ms']} noise={v['noise']}")
        return 0

    if mode == "freeze":
        PAIRS_PATH.write_text(json.dumps(pairs_obj, indent=2) + "\n", encoding="ascii")
        RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
        print(f"FROZEN_PAIRS_SHA256={sha256_file(PAIRS_PATH)}")
        print(f"FROZEN_RESULTS_SHA256={sha256_file(RESULTS_PATH)}")
        print(f"CATOS_V34_FREEZE_PASSED=YES total_wall_s={results['total_wall_seconds']}")
        return 0

    # Independent scratch-only replay: NEVER modifies frozen PAIRS_PATH or RESULTS_PATH!
    frozen_pairs = json.loads(PAIRS_PATH.read_text(encoding="ascii"))
    require(frozen_pairs["plan_sha256"] == pairs_obj["plan_sha256"], "Replay plan_sha256 mismatch")
    for k in frozen_pairs["rows"]:
        r_row = pairs_obj["rows"][k]
        require(r_row["valid"] is True and r_row["noise"] == 0, f"Replay {k} failed validity/noise")
    (SCRATCH / "replay_pairs.json").write_text(json.dumps(pairs_obj, indent=2) + "\n", encoding="ascii")
    (SCRATCH / "replay_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print("REPLAY_PARITY_VERIFIED=YES")
    print(f"CATOS_V34_ALL_INVARIANTS_PASSED=YES total_wall_s={results['total_wall_seconds']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
