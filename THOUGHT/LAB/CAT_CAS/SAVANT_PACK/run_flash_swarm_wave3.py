#!/usr/bin/env python3
"""run_flash_swarm_wave3.py - Wave-3 DeepSeek v4.1 Flash swarm on CAT_CAS Tracks 1-6 & FORMULA v1."""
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
GEN = SCRIPT_DIR / "_generated" / "swarm_wave3"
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


def build_tracks_bundle(track_dirs: List[str], out_bundle: Path) -> int:
    lines = [f"# CAT_CAS TRACKS SUMMARY: {', '.join(track_dirs)}\n"]
    cnt = 0
    for td in track_dirs:
        tpath = CC / td
        if not tpath.is_dir():
            continue
        for exp in sorted(tpath.iterdir()):
            if not exp.is_dir() or exp.name.startswith("."):
                continue
            cnt += 1
            mds = sorted(exp.glob("*.md"))
            pys = sorted(exp.glob("*.py"))
            lines.append(f"## {td}/{exp.name} (mds={[m.name for m in mds[:4]]}, pys={len(pys)})")
            # Prioritize REPORT / CLAIM_LEDGER / AUDIT / README
            picked = sorted(
                mds,
                key=lambda m: (
                    0 if any(k in m.name.upper() for k in ("AUDIT", "CLAIM_LEDGER", "REPORT", "MASTER")) else 1,
                    m.name,
                ),
            )[:2]
            for mf in picked:
                txt = mf.read_text(encoding="utf-8", errors="replace").splitlines()
                lines.append(f"### {mf.name}")
                lines.extend(txt[:22])
            if not picked and pys:
                txt = pys[0].read_text(encoding="utf-8", errors="replace").splitlines()
                lines.append(f"### {pys[0].name}")
                lines.extend(txt[:16])
            lines.append("")
    atomic_write(out_bundle, "\n".join(lines))
    return cnt


def build_formula_v1_bundle(qdirs: List[Path], label: str, out_bundle: Path) -> int:
    lines = [f"# FORMULA v1 QUESTIONS AUDIT BUNDLE: {label} ({len(qdirs)} dirs)\n"]
    for qd in qdirs:
        mds = sorted(qd.rglob("*.md"))
        verdicts = [m for m in mds if "VERDICT" in m.name.upper() or "REPORT" in m.name.upper() or "SUMMARY" in m.name.upper()]
        lines.append(f"## {qd.name} (total_mds={len(mds)}, verdict_files={[v.name for v in verdicts[:3]]})")
        for mf in (verdicts[:1] or mds[:1]):
            txt = mf.read_text(encoding="utf-8", errors="replace").splitlines()
            lines.extend(txt[:18])
        lines.append("")
    atomic_write(out_bundle, "\n".join(lines))
    return len(qdirs)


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
    b_t13 = GEN / "bundle_tracks_1_3.md"
    b_t46 = GEN / "bundle_tracks_4_6.md"
    c13 = build_tracks_bundle(["1_foundations", "2_substrate_expansion", "3_physics_complexity"], b_t13)
    c46 = build_tracks_bundle(["4_holographic", "5_topological_proofs", "6_frontier_phases"], b_t46)

    qroot = LAB / "FORMULA/v1/questions"
    all_qdirs = sorted(d for d in qroot.iterdir() if d.is_dir() and not d.name.startswith(".")) if qroot.is_dir() else []
    mid = len(all_qdirs) // 2
    b_f1 = GEN / "bundle_formula_v1_part1.md"
    b_f2 = GEN / "bundle_formula_v1_part2.md"
    cf1 = build_formula_v1_bundle(all_qdirs[:mid], "part1", b_f1)
    cf2 = build_formula_v1_bundle(all_qdirs[mid:], "part2", b_f2)
    print(f"Prepared 4 Wave-3 bundles: tracks1-3({c13}), tracks4-6({c46}), formula_v1_p1({cf1}), formula_v1_p2({cf2})")

    track_prompt = (
        "Do NOT call any tools or edit any files. Analyze ONLY the attached CAT_CAS track experiment summaries. "
        "Output ONLY valid strict ASCII JSON (never use unescaped double quotes inside string values; use single quotes) with schema: "
        '{"tracks": "<label>", "experiments": [{"path": "<track/exp_dir>", "status": "VERIFIED_BASELINE|DORMANT_GOLD|REFUTED_OR_CLOSED", '
        '"one_line_result": "<concrete substance>", "ceiling_or_obstruction": "<exact claim ceiling or obstruction>"}]}.'
    )
    formula_prompt = (
        "Do NOT call any tools or edit any files. Analyze ONLY the attached FORMULA v1 question directories. "
        "Output ONLY valid strict ASCII JSON (never use unescaped double quotes inside string values; use single quotes) with schema: "
        '{"part": "<part>", "questions": [{"dir": "<exact dir name>", "has_verdict_file": <true|false>, '
        '"recorded_status": "VERIFIED|PARTIAL|FALSIFIED|INCONCLUSIVE|MISSING_VERDICT", "summary": "<1-line summary>"}]}.'
    )

    jobs = [
        {"name": "tracks_1_3", "bundle": b_t13, "prompt": track_prompt, "out_path": CC / "control/records_tracks_1_3.json"},
        {"name": "tracks_4_6", "bundle": b_t46, "prompt": track_prompt, "out_path": CC / "control/records_tracks_4_6.json"},
        {"name": "formula_v1_p1", "bundle": b_f1, "prompt": formula_prompt, "out_path": LAB / "FORMULA/v1/records_v1_part1.json"},
        {"name": "formula_v1_p2", "bundle": b_f2, "prompt": formula_prompt, "out_path": LAB / "FORMULA/v1/records_v1_part2.json"},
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
    print(f"Wave 3 complete: {ok_n}/{len(jobs)} succeeded.")
    return 0 if ok_n == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
