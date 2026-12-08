#!/usr/bin/env python3
"""run_flash_swarm_wave5.py - Wave-5 DeepSeek v4.1 Flash swarm (L1-03 C timing, L1-07 audio dual-lane, Dormant Gold Atlas)."""
from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
GEN = SCRIPT_DIR / "_generated" / "swarm_wave5"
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


def build_c_timing_bundle(out: Path) -> int:
    d18 = CC / "dormant_gold/d18_boundary_program"
    lines = ["# L1-03 C TIMING / LOCK-IN HARNESS HEADERS & SOURCES\n"]
    cnt = 0
    for sub in ["50_5_8_boundary_scaling/src", "50_5_9_instability_edge/src"]:
        sd = d18 / sub
        if not sd.is_dir():
            continue
        for p in sorted(sd.iterdir()):
            if p.is_file() and p.suffix in {".h", ".c"}:
                cnt += 1
                rel = p.relative_to(CC).as_posix()
                lines.append(f"## {rel} ({p.stat().st_size} B)")
                lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines()[:45])
                lines.append("")
    atomic_write(out, "\n".join(lines))
    return cnt


def build_audio_dual_lane_bundle(out: Path) -> int:
    lines = ["# L1-07 AUDIO / CHIRAL DUAL-LANE C HARNESSES\n"]
    cnt = 0
    for p in sorted(CC.rglob("*.c")):
        if any(k in p.name.lower() for k in ("dual_lane", "chiral_dual", "phenom_pdn", "audio_tape")):
            cnt += 1
            rel = p.relative_to(CC).as_posix()
            lines.append(f"## {rel} ({p.stat().st_size} B)")
            lines.extend(p.read_text(encoding="utf-8", errors="replace").splitlines()[:40])
            lines.append("")
    atomic_write(out, "\n".join(lines))
    return cnt


def build_dormant_gold_bundle(out: Path) -> int:
    dg = CC / "dormant_gold"
    lines = ["# DORMANT GOLD DIRECTORIES ATLAS BUNDLE (ALL 9 PEERS)\n"]
    cnt = 0
    for d in sorted(dg.iterdir()):
        if not d.is_dir():
            continue
        cnt += 1
        mds = sorted(d.glob("*.md"))
        if not mds:
            mds = sorted(d.rglob("*.md"))[:4]
        n_files = sum(1 for x in d.rglob("*") if x.is_file())
        lines.append(f"## DIR: dormant_gold/{d.name} ({n_files} files, top_mds={[m.name for m in mds[:5]]})")
        for mf in mds[:3]:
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
    return {"name": name, "ok": True, "sec": round(dt, 1), "out": str(job["out_path"].relative_to(CC))}


def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    b1 = GEN / "bundle_c_timing.md"
    b2 = GEN / "bundle_audio_dual_lane.md"
    b3 = GEN / "bundle_dormant_gold.md"
    c1 = build_c_timing_bundle(b1)
    c2 = build_audio_dual_lane_bundle(b2)
    c3 = build_dormant_gold_bundle(b3)
    print(f"Prepared 3 Wave-5 bundles: c_timing({c1} files), audio_dual_lane({c2} files), dormant_gold({c3} dirs)")

    jobs = [
        {
            "name": "L1-03_c_timing_plan",
            "bundle": b1,
            "out_path": CC / "_lib/c_timing_unification_plan.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached 50_5_8 and 50_5_9 C headers/sources. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"pass": "L1-03", "shared_headers_proposed": [{"header": "_lib/c/timing/<name>.h", "symbols": ["<fn/struct>"], "source_files": ["<rel path>"]}], '
                '"divergences_to_parameterize": ["<diff>"], "regression_gate": "<how to verify byte-identical telemetry>"}.'
            ),
        },
        {
            "name": "L1-07_audio_dual_lane_plan",
            "bundle": b2,
            "out_path": CC / "_lib/audio_dual_lane_unification_plan.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached dual-lane C harnesses. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"pass": "L1-07", "variants_found": [{"path": "<rel path>", "mode": "<short role>", "key_params": ["<param>"]}], '
                '"unified_cli_flags": ["--mode ...", "--carrier ..."], "regression_targets": ["E144-E151 signatures"]}.'
            ),
        },
        {
            "name": "DORMANT_GOLD_ATLAS",
            "bundle": b3,
            "out_path": CC / "dormant_gold/DORMANT_GOLD_ATLAS.json",
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached 9 dormant_gold directories. "
                "Output ONLY valid strict ASCII JSON (use single quotes inside string values) with schema: "
                '{"schema": "cat_cas.dormant_gold_atlas.v1", "updated": "2026-12-08", '
                '"buckets": [{"dir": "dormant_gold/<name>", "salvageable_mechanism": "<what real reusable idea/primitive lives here>", '
                '"potential_wall_bridge": "<which C-Wall 0..4 or active track it could help, or infrastructure>", '
                '"claim_ceiling": "<honest ceiling>", "revisit_trigger": "<when to reopen>"}]}.'
            ),
        },
    ]

    print(f"Launching {len(jobs)} parallel {MODEL} workers...", flush=True)
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run_worker, j) for j in jobs]):
            res = fut.result()
            if res["ok"]:
                ok_n += 1
                print(f"  [OK] {res['name']} ({res['sec']}s) -> {res['out']}", flush=True)
            else:
                print(f"  [FAIL] {res['name']} ({res['sec']}s): {res['err']}", flush=True)
    print(f"Wave 5 complete: {ok_n}/{len(jobs)} succeeded.")
    return 0 if ok_n == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
