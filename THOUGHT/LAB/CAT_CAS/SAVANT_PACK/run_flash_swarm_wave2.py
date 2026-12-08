#!/usr/bin/env python3
"""run_flash_swarm_wave2.py - Wave-2 DeepSeek v4.1 Flash swarm for Wall Audit E1..E235 indexing."""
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
GEN = SCRIPT_DIR / "_generated" / "swarm_wave2"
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


def build_e_bundle(lo: int, hi: int, out_bundle: Path) -> int:
    audit = CC / "active/c_wall_0_dihedral/wall_and_dynamics_audit"
    exp_dir = audit / "experiments"
    rep_dir = audit / "reports"
    e_re = re.compile(r"^(?:REPORT_)?E(\d+)")

    by_num: Dict[int, Dict[str, List[Path]]] = {}
    for folder, key in [(exp_dir, "exp"), (rep_dir, "rep")]:
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if not p.is_file():
                continue
            m = e_re.match(p.name)
            if not m:
                continue
            n = int(m.group(1))
            if lo <= n <= hi:
                by_num.setdefault(n, {"exp": [], "rep": []})[key].append(p)

    lines = [f"# WALL AUDIT EXPERIMENTS E{lo}..E{hi} ({len(by_num)} numbered entries)\n"]
    for n in sorted(by_num.keys()):
        exps = [p.name for p in by_num[n]["exp"] if p.suffix in {".py", ".c", ".rs"}]
        reps = [p for p in by_num[n]["rep"] if p.suffix == ".md"]
        lines.append(f"## E{n} | code={exps[:3]} | reports={[r.name for r in reps[:2]]}")
        if reps:
            txt = reps[0].read_text(encoding="utf-8", errors="replace").splitlines()
            lines.extend(txt[:16])
        elif by_num[n]["exp"]:
            py = next((p for p in by_num[n]["exp"] if p.suffix == ".py"), by_num[n]["exp"][0])
            txt = py.read_text(encoding="utf-8", errors="replace").splitlines()
            lines.extend(txt[:14])
        lines.append("")
    atomic_write(out_bundle, "\n".join(lines))
    return len(by_num)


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
    return {"name": name, "ok": True, "sec": round(dt, 1), "out": str(job["out_path"].relative_to(CC)), "n": len(parsed.get("experiments", []))}


def main() -> int:
    GEN.mkdir(parents=True, exist_ok=True)
    audit = CC / "active/c_wall_0_dihedral/wall_and_dynamics_audit"
    ranges = [(1, 99, "E1_E99"), (100, 149, "E100_E149"), (150, 199, "E150_E199"), (200, 235, "E200_E235")]
    jobs = []
    for lo, hi, tag in ranges:
        b = GEN / f"bundle_{tag}.md"
        cnt = build_e_bundle(lo, hi, b)
        print(f"Prepared {tag}: {cnt} numbered experiments")
        prompt = (
            f"Do NOT call any tools or edit any files. Analyze ONLY the attached wall-audit experiment summaries for {tag}. "
            "Output ONLY valid strict ASCII JSON (never put unescaped double quotes inside string values; use single quotes instead) with schema: "
            f'{{"range": "{tag}", "experiments": [{{"id": "E<num>", "frame": "bridge|readout|calibration|unknown", '
            '"status": "VERIFIED_BASELINE|DORMANT_GOLD|REFUTED_OR_CLOSED|ACTIVE_FRONTIER", '
            '"one_line_finding": "<crisp 1-line finding/verdict>"}}], "key_closures": ["<short closed dead-end>"]}}.'
        )
        jobs.append({
            "name": f"L2_wall_audit_{tag}",
            "bundle": b,
            "prompt": prompt,
            "out_path": audit / f"records_{tag}.json",
        })

    print(f"Launching {len(jobs)} parallel {MODEL} workers...", flush=True)
    ok_n = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fut in concurrent.futures.as_completed([pool.submit(run_worker, j) for j in jobs]):
            res = fut.result()
            if res["ok"]:
                ok_n += 1
                print(f"  [OK] {res['name']} ({res['sec']}s, {res['n']} exps) -> {res['out']}", flush=True)
            else:
                print(f"  [FAIL] {res['name']} ({res['sec']}s): {res['err']}", flush=True)
    print(f"Wave 2 complete: {ok_n}/{len(jobs)} succeeded.")
    return 0 if ok_n == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
