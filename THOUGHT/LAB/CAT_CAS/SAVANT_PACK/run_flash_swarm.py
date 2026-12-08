#!/usr/bin/env python3
"""run_flash_swarm.py - Parallel DeepSeek v4.1 Flash swarm dispatcher via opencode.

Runs Wave-1 strictly disjoint Layer-2 indexing, classification, and salvage
tasks in parallel using `opencode-go/deepseek-v4.1-flash`, pre-bundling each
worker's compact input slice via `-f` and validating output JSON/ASCII before
atomic writes. Zero concurrent git ops, zero shared-file races.

Usage:
  python3 THOUGHT/LAB/CAT_CAS/SAVANT_PACK/run_flash_swarm.py --wave 1
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent
LAB = CC.parent
GEN = SCRIPT_DIR / "_generated" / "swarm_wave1"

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
        "\u2208": "in", "\u03c0": "pi", "\u03b5": "eps", "\u03a9": "Omega",
        "\u0398": "Theta",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json|markdown|md)?\s*\n(.*)\n```\s*$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def summarize_stage_dir(stage_dir: Path) -> str:
    lines = [f"## STAGE: {stage_dir.name}"]
    files = sorted(stage_dir.rglob("*"))
    py_n = sum(1 for f in files if f.is_file() and f.suffix == ".py")
    lean_n = sum(1 for f in files if f.is_file() and f.suffix == ".lean")
    md_files = [f for f in files if f.is_file() and f.suffix == ".md"]
    lines.append(f"files: total={sum(1 for f in files if f.is_file())}, py={py_n}, lean={lean_n}, md={len(md_files)}")
    # Pull headings + top 25 lines + tail 10 lines from each md (capped)
    for mf in md_files[:6]:
        rel = mf.relative_to(stage_dir).as_posix()
        txt = mf.read_text(encoding="utf-8", errors="replace").splitlines()
        head = txt[:28]
        verdicts = [ln for ln in txt[28:] if any(k in ln.upper() for k in ("VERDICT", "STATUS", "CEILING", "THEOREM", "PRUNED", "CLOSED", "OBSTRUCTION", "PASS", "FAIL", "KISSAT", "KILL"))][:15]
        lines.append(f"### MD: {rel}")
        lines.extend(head)
        if verdicts:
            lines.append("--- key lines ---")
            lines.extend(verdicts)
    if not md_files:
        # Grab docstrings of top 3 py files
        for pf in [f for f in files if f.is_file() and f.suffix == ".py"][:3]:
            rel = pf.relative_to(stage_dir).as_posix()
            head = pf.read_text(encoding="utf-8", errors="replace").splitlines()[:22]
            lines.append(f"### PY: {rel}")
            lines.extend(head)
    return "\n".join(lines) + "\n"


def build_neon_bundle(stage_min: int, stage_max: int, out_bundle: Path) -> int:
    base = CC / "baselines/b09_catalytic_register_records/n_stages"
    stage_re = re.compile(r"^n(\d+)")
    blocks = []
    matched = 0
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        m = stage_re.match(d.name)
        if not m:
            continue
        num = int(m.group(1))
        if stage_min <= num <= stage_max:
            blocks.append(summarize_stage_dir(d))
            matched += 1
    atomic_write(out_bundle, "\n".join(blocks))
    return matched


def build_milestones_bundle(out_bundle: Path) -> int:
    mdir = CC / "primitives/p02_phase_algebra/milestones"
    by_prefix: Dict[str, List[str]] = collections.defaultdict(list)
    total = 0
    for p in sorted(mdir.iterdir()):
        if not p.is_file():
            continue
        total += 1
        pref = p.name.split("_")[0].lower()
        by_prefix[pref].append(p.name)
    lines = [
        f"# CAT_CAS_PHASE_FRONTIER FLAT MILESTONES INVENTORY ({total} files)",
        "",
        "Grouped by case-insensitive leading prefix:",
        "",
    ]
    for pref, names in sorted(by_prefix.items(), key=lambda kv: -len(kv[1])):
        sample = ", ".join(names[:12])
        more = f" ... (+{len(names)-12} more)" if len(names) > 12 else ""
        lines.append(f"- `{pref}` ({len(names)} files): {sample}{more}")
    atomic_write(out_bundle, "\n".join(lines) + "\n")
    return total


def build_archive_and_tomo_bundle(out_bundle: Path) -> Tuple[int, int]:
    lines = ["# ARCHIVE DIRECTORIES SUMMARY\n"]
    arch_dir = CC / "archive"
    arch_count = 0
    for d in sorted(arch_dir.rglob("*")):
        if d.is_file() and d.suffix == ".md":
            arch_count += 1
            rel = d.relative_to(CC).as_posix()
            txt = d.read_text(encoding="utf-8", errors="replace").splitlines()
            lines.append(f"## {rel}")
            lines.extend(txt[:25])
            lines.append("")

    lines.append("\n# D07 PMU CARRIER TOMOGRAPHY SUBDIRECTORIES\n")
    tomo_dir = CC / "dormant_gold/d07_pmu_carrier_tomography"
    tomo_count = 0
    for sub in sorted(tomo_dir.iterdir()):
        if not sub.is_dir():
            continue
        tomo_count += 1
        mds = sorted(sub.glob("*.md"))
        files_n = sum(1 for x in sub.rglob("*") if x.is_file())
        lines.append(f"## DIR: {sub.name} ({files_n} files, mds={[m.name for m in mds[:4]]})")
        for mf in mds[:2]:
            head = mf.read_text(encoding="utf-8", errors="replace").splitlines()[:15]
            lines.extend(head)
        lines.append("")
    atomic_write(out_bundle, "\n".join(lines) + "\n")
    return arch_count, tomo_count


def run_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    name = job["name"]
    bundle = job["bundle"]
    prompt = job["prompt"]
    out_path: Path = job["out_path"]
    expect_json: bool = job["expect_json"]
    t0 = time.time()

    cmd = [
        "opencode", "run",
        "--archived", "--auto",
        "--format", "json",
        "-m", MODEL,
        "-f", str(bundle),
        prompt,
    ]
    proc = subprocess.run(cmd, cwd=str(LAB), capture_output=True, text=True)
    dt = time.time() - t0
    chunks = []
    meta = {}
    errors = []
    for line in proc.stdout.splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        et = ev.get("type")
        if et == "text":
            txt = ev.get("part", {}).get("text", "")
            if txt:
                chunks.append(txt)
        elif et == "step_finish":
            meta = ev.get("part", {})
        elif et == "error":
            errors.append(ev)

    raw_text = strip_code_fences("".join(chunks))
    if proc.returncode != 0 or errors or not raw_text:
        return {"name": name, "ok": False, "sec": round(dt, 1), "rc": proc.returncode, "errors": errors, "stderr": proc.stderr[-300:]}

    clean_text = to_ascii(raw_text)
    if expect_json:
        try:
            parsed = json.loads(clean_text)
        except json.JSONDecodeError as exc:
            # Try salvaging outermost JSON object
            start = clean_text.find("{")
            end = clean_text.rfind("}")
            if start >= 0 and end > start:
                try:
                    parsed = json.loads(clean_text[start : end + 1])
                except json.JSONDecodeError as exc2:
                    raw_fail = GEN / f"failed_{name}.txt"
                    atomic_write(raw_fail, clean_text)
                    return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"invalid json: {exc2} (saved {raw_fail.name})"]}
            else:
                raw_fail = GEN / f"failed_{name}.txt"
                atomic_write(raw_fail, clean_text)
                return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"invalid json: {exc} (saved {raw_fail.name})"]}
        atomic_write(out_path, json.dumps(parsed, indent=2) + "\n")
    else:
        atomic_write(out_path, clean_text.strip() + "\n")

    return {
        "name": name,
        "ok": True,
        "sec": round(dt, 1),
        "out": str(out_path.relative_to(CC)),
        "chars": out_path.stat().st_size,
        "tokens": meta.get("tokens", {}),
        "cost": meta.get("cost", 0),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parallel DeepSeek v4.1 Flash swarm Wave 1.")
    parser.add_argument("--workers", type=int, default=6, help="Max concurrent opencode Flash workers")
    parser.add_argument("--only-missing", action="store_true", help="Skip jobs whose output file already exists")
    args = parser.parse_args()

    GEN.mkdir(parents=True, exist_ok=True)
    b1 = GEN / "bundle_n1_n14.md"
    b2 = GEN / "bundle_n15_n24.md"
    b3 = GEN / "bundle_n25_n34.md"
    b4 = GEN / "bundle_n35_n44.md"
    b5 = GEN / "bundle_milestones.md"
    b6 = GEN / "bundle_archive_tomo.md"

    c1 = build_neon_bundle(1, 14, b1)
    c2 = build_neon_bundle(15, 24, b2)
    c3 = build_neon_bundle(25, 34, b3)
    c4 = build_neon_bundle(35, 44, b4)
    c5 = build_milestones_bundle(b5)
    c6_a, c6_t = build_archive_and_tomo_bundle(b6)
    print(f"Prepared 6 disjoint Wave-1 bundles: n1-14({c1}), n15-24({c2}), n25-34({c3}), n35-44({c4}), milestones({c5} files), archive+tomo({c6_a} mds, {c6_t} dirs)")

    neon_prompt_tpl = (
        "Do NOT call any tools or edit any files. Analyze ONLY the attached stage summaries for {rng}. "
        "Output ONLY valid strict ASCII JSON (no prose outside JSON; never put unescaped double quotes inside string values, use single quotes instead) with schema: "
        '{{"range": "{rng}", "stages": [{{"dir": "<exact dir name>", "wall_target": "<C-Wall 0..4 or SAT/ZK/other>", '
        '"status": "VERIFIED_BASELINE|DORMANT_GOLD|REFUTED_OR_CLOSED", "lean_files": <int>, '
        '"one_line_result": "<concrete finding>", "obstruction_or_ceiling": "<exact barrier or claim ceiling>"}}], '
        '"do_not_repeat_summary": ["<short bullet of dead ends in this range>"]}}.'
    )

    jobs = [
        {
            "name": "L2-07_neon_n1_n14",
            "bundle": b1,
            "prompt": neon_prompt_tpl.format(rng="n1..n14"),
            "out_path": CC / "baselines/b09_catalytic_register_records/records_n1_n14.json",
            "expect_json": True,
        },
        {
            "name": "L2-08_neon_n15_n24",
            "bundle": b2,
            "prompt": neon_prompt_tpl.format(rng="n15..n24"),
            "out_path": CC / "baselines/b09_catalytic_register_records/records_n15_n24.json",
            "expect_json": True,
        },
        {
            "name": "L2-09_neon_n25_n34",
            "bundle": b3,
            "prompt": neon_prompt_tpl.format(rng="n25..n34"),
            "out_path": CC / "baselines/b09_catalytic_register_records/records_n25_n34.json",
            "expect_json": True,
        },
        {
            "name": "L2-10_neon_n35_n44",
            "bundle": b4,
            "prompt": neon_prompt_tpl.format(rng="n35..n44"),
            "out_path": CC / "baselines/b09_catalytic_register_records/records_n35_n44.json",
            "expect_json": True,
        },
        {
            "name": "L2-01_04_milestones_partition",
            "bundle": b5,
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached flat milestone inventory. "
                "Classify EVERY leading prefix listed in the bundle into one of 6 target subdirectories: "
                "'algebraic', 'catvm', 'growing_rotor_finite_field', 'continuous_kerr_stokes_su2', 'scaffolding', or 'misc_docs'. "
                "Keep 'qualify' in 'scaffolding'. Keep 'f17','f103','growing','necklace','zeta5','four','cubic','cyclotomic' in 'growing_rotor_finite_field'. "
                "Keep 'catvm','phase','streaming' in 'catvm'. Keep 'continuous','kerr','stokes','su2' in 'continuous_kerr_stokes_su2'. "
                "Output ONLY valid ASCII JSON: "
                '{"families": {"algebraic": ["prefix", ...], "catvm": [...], "growing_rotor_finite_field": [...], '
                '"continuous_kerr_stokes_su2": [...], "scaffolding": [...], "misc_docs": [...]}, '
                '"notes": ["<short pairing rule to keep FORMAT/RESULTS/REVIEW together>"]}.'
            ),
            "out_path": CC / "primitives/p02_phase_algebra/PARTITION_PLAN.json",
            "expect_json": True,
        },
        {
            "name": "L2-06_archive_salvage_and_tomo_index",
            "bundle": b6,
            "prompt": (
                "Do NOT call any tools or edit any files. Analyze ONLY the attached archive docs and d07 PMU tomography dirs. "
                "Output ONLY valid ASCII JSON with two top-level keys: "
                '{"archive_salvage": [{"path": "<rel path>", "tag": "IDEA_GOLD_REIMPLEMENT|EVIDENCE_INVALID_DO_NOT_CITE|HISTORY_ONLY", '
                '"reason": "<1-line reason>"}], '
                '"tomography_dirs": [{"dir": "<exact dir name>", "bucket": "official|exploratory_screen|orbit_coupling|runs_data", '
                '"needs_claim_none_header": <true|false>, "summary": "<1-line summary>"}]}.'
            ),
            "out_path": CC / "dormant_gold/d07_pmu_carrier_tomography/WAVE1_SALVAGE_AND_TOMO_INDEX.json",
            "expect_json": True,
        },
    ]

    if args.only_missing:
        jobs = [j for j in jobs if not j["out_path"].exists()]
    print(f"Launching {len(jobs)} parallel {MODEL} workers...", flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_worker, j): j["name"] for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            status = "OK" if res["ok"] else "FAIL"
            print(f"  [{status}] {res['name']} ({res['sec']}s) -> {res.get('out', res.get('errors'))}", flush=True)

    failed = [r for r in results if not r["ok"]]
    print(f"\nWave 1 complete: {len(results) - len(failed)}/{len(results)} succeeded.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
