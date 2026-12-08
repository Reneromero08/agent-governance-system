#!/usr/bin/env python3
"""run_flash_swarm_wave4.py - Wave-4 DeepSeek v4.1 Flash swarm (Lean, QEMU registry, Bounties, Sibling Labs)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
GEN = SCRIPT_DIR / "_generated" / "swarm_wave4"
MODEL = "opencode-go/deepseek-v4.1-flash"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def to_ascii(text: str) -> str:
    repls = {
        "\u2014": "--", "\u2013": "-", "\u2192": "->", "\u2190": "<-",
        "\u2194": "<->", "\u2264": "<=", "\u2265": ">=", "\u2260": "!=",
        "\u2248": "~=", "\u00d7": "x", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2026": "...", "\u00b7": "*",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def strip_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def build_lean_common_bundle(out: Path) -> int:
    targets = ["CommRing.lean", "Ring.lean", "Mat.lean", "Poly3.lean", "Poly4.lean", "Poly5.lean", "FinSum.lean", "AxiomAudit.lean"]
    lines = ["# DUPLICATED LEAN UTILITY MODULES AUDIT\n"]
    cnt = 0
    for p in sorted(CC.rglob("*.lean")):
        if ".lake" in p.parts or p.name not in targets:
            continue
        cnt += 1
        raw = p.read_bytes()
        h = hashlib.sha256(raw).hexdigest()[:12]
        rel = p.relative_to(CC).as_posix()
        head = raw.decode("utf-8", errors="replace").splitlines()[:14]
        lines.append(f"## {rel} ({len(raw)} B, sha={h})")
        lines.extend(head)
        lines.append("")
    atomic_write(out, "\n".join(lines))
    return cnt


def build_qemu_bundle(out: Path) -> int:
    qroot = CC / "primitives/p03_qemu_phase_devices"
    dirs = sorted(d for d in qroot.iterdir() if d.is_dir())
    v14 = CC / "archive/a03_retired_frontiers/phase_qemu_v14"
    if v14.is_dir():
        dirs.append(v14)
    lines = [f"# PHASE-QEMU DEVICES V0..V14 INVENTORY ({len(dirs)} dirs)\n"]
    for d in dirs:
        rel = d.relative_to(CC).as_posix()
        files = sorted(x.name for x in d.iterdir() if x.is_file())
        lines.append(f"## {d.name} | path={rel} | files={files[:8]}")
        mds = sorted(d.glob("*.md"))
        for mf in mds[:2]:
            lines.append(f"### {mf.name}")
            lines.extend(mf.read_text(encoding="utf-8", errors="replace").splitlines()[:22])
        lines.append("")
    atomic_write(out, "\n".join(lines))
    return len(dirs)


def build_bounty_bundle(out: Path) -> int:
    ef = CC / "active/external_frontiers"
    lines = ["# EXTERNAL FRONTIERS (51-63) BOUNTY & STATUS AUDIT\n"]
    for top_md in ["GOALPOST_LEDGER.md", "NEON_BOUNTY_EXPANSION_LEDGER.md", "README.md"]:
        p = ef / top_md
        if p.is_file():
            lines.append(f"## TOP: {top_md}")
            lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines()[:45])
            lines.append("")
    cnt = 0
    for d in sorted(ef.iterdir()):
        if not d.is_dir() or d.name in {"shared", "templates"}:
            continue
        cnt += 1
        mds = sorted(d.glob("*.md"))
        lines.append(f"## DIR: {d.name} (mds={[m.name for m in mds[:5]]})")
        for mf in mds[:2]:
            lines.append(f"### {mf.name}")
            lines.extend(mf.read_text(encoding="utf-8", errors="replace").splitlines()[:20])
        lines.append("")
    atomic_write(out, "\n".join(lines))
    return cnt


def build_siblings_bundle(out: Path) -> int:
    lines = ["# THOUGHT/LAB SIBLING PROJECTS INVENTORY (10 NON-CAT_CAS PROJECTS)\n"]
    cnt = 0
    for d in sorted(LAB.iterdir()):
        if not d.is_dir() or d.name.startswith(".") or d.name == "CAT_CAS":
            continue
        cnt += 1
        n_files = sum(len(fs) for r, ds, fs in os.walk(d) if ".git" not in r and "__pycache__" not in r and ".lake" not in r)
        top_mds = sorted(d.glob("*.md"))
        doc_mds = sorted((d / "docs").glob("*.md")) if (d / "docs").is_dir() else []
        lines.append(f"## PROJECT: {d.name} ({n_files} files, top_mds={[m.name for m in top_mds[:6]]})")
        for mf in (top_mds[:2] + doc_mds[:1]):
            lines.append(f"### {mf.relative_to(d).as_posix()}")
            lines.extend(mf.read_text(encoding="utf-8", errors="replace").splitlines()[:22])
        lines.append("")
    atomic_write(out, "\n".join(lines))
    return cnt


def run_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    name = job["name"]
    t0 = time.time()
    cmd = [
        "opencode", "run",
        "--archived", "--auto",
        "--format", "json",
        "-m", MODEL,
        "-f", str(job["bundle"]),
        job["prompt"],
    ]
    proc = subprocess.run(cmd, cwd=str(LAB), capture_output=True, text=True)
    dt = time.time() - t0
    chunks = []
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "text":
            txt = ev.get("part", {}).get("text", "")
            if txt:
                chunks.append(txt)
    clean = to_ascii(strip_fences("".join(chunks)))
    try:
        parsed = json.loads(clean)
    except json.JSONDecodeError:
        s, e = clean.find("{"), clean.rfind("}")
        if s >= 0 and e > s:
            try:
                parsed = json.loads(clean[s : e + 1])
            except json.JSONDecodeError as exc:
                atomic_write(GEN / f"failed_{name}.txt", clean)
                return {"name": name, "ok": False, "sec": round(dt, 1), "err": str(exc)}
        else:
            atomic_write(GEN / f"failed_{name}.txt", clean)
            return {"name": name, "ok": False, "sec": round(dt, 1), "err": "no json"}
    atomic_write(job["out_path"], json.dumps(parsed, indent=2) + "\n")
    return {"name": name, "ok": True, "sec": round(dt, 1), "out": str(job["out_path"].relative_to(LAB))}


def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    b1 = GEN / "bundle_lean_common.md"
    b2 = GEN / "bundle_qemu_registry.md"
    b3 = GEN / "bundle_bounty_status.md"
    b4 = GEN / "bundle_siblings.md"
    c1 = build_lean_common_bundle(b1)
    c2 = build_qemu_bundle(b2)
    c3 = build_bounty_bundle(b3)
    c4 = build_siblings_bundle(b4)
    print(f"Prepared 4 Wave-4 bundles: lean({c1}), qemu({c2}), bounties({c3}), siblings({c4})")

    jobs = [
        {
            "name": "L1-02_lean_common_audit",
            "bundle": b1,
            "out_path": CC / "control/LEAN_COMMON_AUDIT.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached duplicated Lean utility modules. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"pass": "L1-02", "modules": [{"module_name": "<CommRing|Ring|Mat|AxiomAudit|...>", '
                '"instances": ["<rel path>"], "identical_groups": <int>, '
                '"extraction_recommendation": "<1-line recommendation for _lib/lean/>"}], "notes": ["<short note>"]}.'
            ),
        },
        {
            "name": "L1-06_phase_qemu_registry",
            "bundle": b2,
            "out_path": CC / "primitives/p03_qemu_phase_devices/PHASE_QEMU_REGISTRY.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached Phase-QEMU V0..V14 inventory. "
                "Note that V13 is the highest compiled hardware-absence gate and V14 is archived/superseded. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"schema": "cat_cas.phase_qemu_registry.v1", "highest_compiled_milestone": "phase_qemu_v13_hardware_adapter_gate", '
                '"devices": [{"version": "<v0..v14>", "dir": "<exact dir>", "path": "<rel path>", '
                '"role": "COMPILED_DEVICE|MECHANISM_SEARCH_TWIN|ARCHIVED_SUPERSEDED", '
                '"claim_ceiling": "<short ceiling>", "summary": "<1-line summary>"}]}.'
            ),
        },
        {
            "name": "S3_20_bounty_status",
            "bundle": b3,
            "out_path": CC / "active/external_frontiers/BOUNTY_STATUS.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached External Frontiers 51-63 docs. "
                "Do NOT quote stale prize dollar amounts as live truth. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"schema": "cat_cas.bounty_status.v1", "audited_date": "2026-12-08", '
                '"policy": "Never quote historical prize dollar amounts from memory; verify official URL before claiming.", '
                '"frontiers": [{"dir": "<exact dir>", "status": "ACTIVE_ENGINE|ROADMAP_ONLY|PAUSED_OR_UNKNOWN", '
                '"claim_ceiling": "<short ceiling>", "summary": "<1-line summary>"}]}.'
            ),
        },
        {
            "name": "S4_1_sibling_projects_index",
            "bundle": b4,
            "out_path": LAB / "SIBLING_PROJECTS_INDEX.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached 10 THOUGHT/LAB sibling projects. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"schema": "thought_lab.siblings.v1", "updated": "2026-12-08", '
                '"projects": [{"name": "<DIR>", "status": "ACTIVE_FRONTIER|DORMANT_GOLD|VERIFIED_BASELINE|ARCHIVED", '
                '"front_door": "<best relative file to read first>", "one_line_purpose": "<concise purpose>", '
                '"cat_cas_bridge": "<1-line link to CAT_CAS or none>"}]}.'
            ),
        },
    ]

    print(f"Launching {len(jobs)} parallel {MODEL} workers...", flush=True)
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run_worker, j) for j in jobs]):
            res = fut.result()
            if res["ok"]:
                ok_n += 1
                print(f"  [OK] {res['name']} ({res['sec']}s) -> {res['out']}", flush=True)
            else:
                print(f"  [FAIL] {res['name']} ({res['sec']}s): {res['err']}", flush=True)
    print(f"Wave 4 complete: {ok_n}/{len(jobs)} succeeded.")
    return 0 if ok_n == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
