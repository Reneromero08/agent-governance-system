#!/usr/bin/env python3
"""run_flash_swarm_pass2.py - 4-worker DeepSeek v4.1 Flash labor swarm for CAT_CAS Refactor Pass #2.

Runs 4 strictly disjoint read-only analysis / codegen jobs in parallel using
`opencode-go/deepseek-v4.1-flash` inside an isolated temp cwd so workers never
drop stray scratch files into the repository tree:
  - F1 (f1_active_path_audit): Classify all active/**/*.py legacy path hits -> control/PATH_RESOLUTION_AUDIT.json
  - F2 (f2_d07_tsv_audit): Classify all d07/**/*.py .tsv readers -> dormant_gold/d07_pmu_carrier_tomography/D07_DATA_PATH_AUDIT.json
  - F3 (f3_lean_unify): Reconcile _lib/lean/{CommRing,Ring,Mat,CatCasLib}.lean + lakefile.toml (fix Mat.lean import & CRing collision)
  - F4 (f4_c_sha256_workers): Generate _lib/c/sha256/{sha256.h,test_sha256.c,Makefile} (NIST KATs) + _lib/c/timing/workers.c
"""
from __future__ import annotations

import argparse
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
GEN = SCRIPT_DIR / "_generated" / "swarm_pass2"
SANDBOX_CWD = GEN / "sandbox_cwd"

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
        "\u0398": "Theta", "\u2200": "forall ", "\u2203": "exists ",
        "\u2194": "<->", "\u2227": "/\\", "\u2228": "\\/", "\u00ac": "not ",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def build_bundles() -> Dict[str, Path]:
    GEN.mkdir(parents=True, exist_ok=True)
    SANDBOX_CWD.mkdir(parents=True, exist_ok=True)

    aliases = json.loads((CC / "control/path_aliases.json").read_text(encoding="utf-8"))
    # Keep top-level directory aliases compact for F1/F2
    dir_aliases = {k: v for k, v in aliases.get("aliases", aliases).items() if not k.endswith(".tsv") and "growing_rotor_finite_field/" not in k}

    # Bundle F1: Active path hits
    lines1 = ["# ACTIVE/**/*.PY PATH-RESOLUTION SCAN\n"]
    lines1.append("## Directory Aliases (control/path_aliases.json)\n```json\n" + json.dumps(dir_aliases, indent=2) + "\n```\n")
    lines1.append("## Matched Lines in active/**/*.py\n")
    for p in sorted((CC / "active").rglob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = []
        for i, ln in enumerate(txt, 1):
            if any(k in ln for k in ("7_decoder", "8_external_frontiers", "HERE.parents[", "THOUGHT/LAB/CAT_CAS")):
                ctx_start = max(0, i - 1)
                ctx_end = min(len(txt), i + 3)
                snippet = " | ".join(x.strip() for x in txt[ctx_start:ctx_end] if x.strip())
                hits.append(f"  L{i}: {snippet[:220]}")
        if hits:
            lines1.append(f"### {p.relative_to(CC).as_posix()}")
            lines1.extend(hits[:12])
            lines1.append("")
    b1 = GEN / "bundle_f1_active_paths.md"
    atomic_write(b1, "\n".join(lines1))

    # Bundle F2: d07 .tsv readers
    lines2 = ["# D07_PMU_CARRIER_TOMOGRAPHY .TSV READERS SCAN\n"]
    lines2.append("## data/INDEX.md\n" + (CC / "data/INDEX.md").read_text(encoding="utf-8") + "\n")
    lines2.append("## Matched .tsv Lines in dormant_gold/d07_pmu_carrier_tomography/**/*.py\n")
    d07 = CC / "dormant_gold/d07_pmu_carrier_tomography"
    for p in sorted(d07.rglob("*.py")):
        txt = p.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = []
        for i, ln in enumerate(txt, 1):
            if ".tsv" in ln.lower():
                hits.append(f"  L{i}: {ln.strip()[:200]}")
        if hits:
            lines2.append(f"### {p.relative_to(CC).as_posix()}")
            lines2.extend(hits[:12])
            lines2.append("")
    b2 = GEN / "bundle_f2_d07_tsv.md"
    atomic_write(b2, "\n".join(lines2))

    # Bundle F3: _lib/lean/ files
    lines3 = ["# _LIB/LEAN MODULE GRAPH AUDIT BUNDLE\n"]
    for name in ("lakefile.toml", "lean-toolchain", "CatCasLib.lean", "CommRing.lean", "Ring.lean", "Mat.lean"):
        fp = CC / "_lib/lean" / name
        if fp.is_file():
            raw = fp.read_text(encoding="utf-8", errors="replace")
            lines3.append(f"## _lib/lean/{name} ({len(raw)} B)\n```\n{raw}\n```\n")
    b3 = GEN / "bundle_f3_lean.md"
    atomic_write(b3, "\n".join(lines3))

    # Bundle F4: C SHA-256 + workers.c
    lines4 = ["# C SHA-256 + WORKERS.C GENERATION BUNDLE\n"]
    for rel in (
        "_lib/c/timing/rdtsc.h",
        "_lib/c/timing/run_config.h",
        "_lib/c/timing/custody.h",
        "_lib/c/timing/workers.h",
        "dormant_gold/d18_boundary_program/50_5_8_boundary_scaling/src/phase5_8_workers.c",
    ):
        fp = CC / rel
        if fp.is_file():
            raw = fp.read_text(encoding="utf-8", errors="replace")
            lines4.append(f"## {rel}\n```c\n{raw}\n```\n")
    b4 = GEN / "bundle_f4_c_sha256_workers.md"
    atomic_write(b4, "\n".join(lines4))

    return {"f1": b1, "f2": b2, "f3": b3, "f4": b4}


def run_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    name = job["name"]
    bundle: Path = job["bundle"]
    prompt: str = job["prompt"]
    mode: str = job["mode"]  # "json_file" or "files_map"
    t0 = time.time()

    cmd = [
        "opencode", "run",
        "--archived", "--auto",
        "--format", "json",
        "-m", MODEL,
        "-f", str(bundle),
        prompt,
    ]
    proc = subprocess.run(cmd, cwd=str(SANDBOX_CWD), capture_output=True, text=True)
    dt = time.time() - t0
    chunks: List[str] = []
    meta: Dict[str, Any] = {}
    errors: List[Any] = []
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

    clean_text = to_ascii(raw_text) if job.get("force_ascii", True) else raw_text
    try:
        parsed = json.loads(clean_text)
    except json.JSONDecodeError:
        s = clean_text.find("{")
        e = clean_text.rfind("}")
        if s >= 0 and e > s:
            try:
                parsed = json.loads(clean_text[s : e + 1])
            except json.JSONDecodeError as exc2:
                raw_fail = GEN / f"failed_{name}.txt"
                atomic_write(raw_fail, clean_text)
                return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"invalid json: {exc2} (saved {raw_fail.name})"]}
        else:
            raw_fail = GEN / f"failed_{name}.txt"
            atomic_write(raw_fail, clean_text)
            return {"name": name, "ok": False, "sec": round(dt, 1), "errors": ["no json object found"]}

    if mode == "json_file":
        out_path: Path = job["out_path"]
        atomic_write(out_path, json.dumps(parsed, indent=2) + "\n")
        return {"name": name, "ok": True, "sec": round(dt, 1), "out": str(out_path.relative_to(CC)), "tokens": meta.get("tokens", {})}

    files_map = parsed.get("files")
    if not isinstance(files_map, dict) or not files_map:
        raw_fail = GEN / f"failed_{name}.txt"
        atomic_write(raw_fail, clean_text)
        return {"name": name, "ok": False, "sec": round(dt, 1), "errors": ["missing 'files' dict"]}

    allowed_prefixes: List[str] = job["allowed_prefixes"]
    written = []
    for rel_path, content in files_map.items():
        if not isinstance(content, str):
            continue
        norm = rel_path.lstrip("/")
        if not any(norm.startswith(p) for p in allowed_prefixes) or ".." in Path(norm).parts:
            return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"disallowed path: {rel_path}"]}
        dst = CC / norm
        out_txt = to_ascii(content) if job.get("force_ascii_files", True) else content
        if not out_txt.endswith("\n"):
            out_txt += "\n"
        atomic_write(dst, out_txt)
        written.append(norm)

    return {"name": name, "ok": True, "sec": round(dt, 1), "files_written": written, "summary": parsed.get("summary", ""), "tokens": meta.get("tokens", {})}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CAT_CAS Pass-2 4-worker DeepSeek Flash swarm.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    bundles = build_bundles()
    jobs = [
        {
            "name": "f1_active_path_audit",
            "bundle": bundles["f1"],
            "mode": "json_file",
            "out_path": CC / "control/PATH_RESOLUTION_AUDIT.json",
            "prompt": (
                "Analyze every file in the attached active/**/*.py path scan against the directory aliases. "
                "Output ONLY a single valid JSON object (strict 7-bit ASCII, use single quotes inside strings) with keys: "
                "`schema` ('cat_cas.path_resolution_audit.v1'), `summary` (counts by disposition), and `files` (array of objects with: "
                "`path`, `disposition` in ['WIRE_RESOLVE_PATH', 'FROZEN_EVIDENCE_DO_NOT_EDIT', 'ALREADY_VALID'], "
                "`broken_lines` (list of line numbers), `legacy_refs` (list of strings), `recommended_target` (new CAT_CAS-relative path or 'FROZEN'), "
                "`reason`). Remember: any file under `active/small_wall_phase6/**/evidence/**` or `active/small_wall_phase6/combined_observability_campaign/v2/**` "
                "is FROZEN_EVIDENCE_DO_NOT_EDIT. Runnable scripts under `wall_and_dynamics_audit/experiments/` with `7_decoder/` or `HERE.parents[4]` "
                "should be `WIRE_RESOLVE_PATH`."
            ),
        },
        {
            "name": "f2_d07_tsv_audit",
            "bundle": bundles["f2"],
            "mode": "json_file",
            "out_path": CC / "dormant_gold/d07_pmu_carrier_tomography/D07_DATA_PATH_AUDIT.json",
            "prompt": (
                "Analyze every Python file in the attached d07_pmu_carrier_tomography .tsv scan against data/INDEX.md. "
                "Output ONLY a single valid JSON object (strict 7-bit ASCII, use single quotes inside strings) with keys: "
                "`schema` ('cat_cas.d07_data_path_audit.v1'), `summary` (counts of official vs screen readers affected), and `readers` (array of objects with: "
                "`path`, `tier` ('official' or 'screens' or 'orbit_coupling'), `tsv_lines` (list of line numbers), "
                "`needs_resolve_path` (bool), `target_data_dir` (relative path under `data/family10h_dumps/` or 'LOCAL_SMALL_TSV'), `notes`)."
            ),
        },
        {
            "name": "f3_lean_unify",
            "bundle": bundles["f3"],
            "mode": "files_map",
            "allowed_prefixes": ["_lib/lean/"],
            "force_ascii": False,
            "force_ascii_files": False,
            "prompt": (
                "Fix the static Lean 4 module graph bug in `_lib/lean/` (Pass L4). Read the attached Lean files carefully. "
                "Currently: (1) `Mat.lean` line 2 says `import CatalyticNC.Ring` which does not exist in `lakefile.toml`; "
                "(2) `CommRing.lean` defines `CatalyticT1.CRing` while `Ring.lean` defines `CatalyticNC.CRing`, creating two incompatible `CRing` classes "
                "when `CatCasLib.lean` imports both `CommRing`, `Ring`, and `Mat`. "
                "Output ONLY a single valid JSON object with keys `files` and `summary` (no markdown fences). "
                "`files` must map ONLY the files that need updating under `_lib/lean/`: "
                "1. `_lib/lean/Mat.lean`: change `import CatalyticNC.Ring` to `import Ring` (preserve ALL theorems/proofs verbatim, keep valid Lean 4.35 syntax). "
                "2. `_lib/lean/CatCasLib.lean`: import `CommRing`, `Ring`, and `Mat`, and include a clear ASCII module docstring explaining the two preserved namespaces "
                "(`CatalyticT1.CRing` for commutative Donahue-verbatim proofs vs `CatalyticNC.CRing`/`CatalyticNC.NRing` for non-commutative matrix/star-algebra proofs) "
                "so downstream stages open exactly one namespace without ambiguity! "
                "3. `_lib/lean/lakefile.toml`: verify clean Lean 4.35 Lake config with `CatCasLib`, `CommRing`, `Ring`, `Mat` libraries and `defaultTargets = [\"CatCasLib\"]`. "
                "Do NOT drop or rewrite any theorems in `Mat.lean` -- keep all proofs 100% intact and only fix the broken import/header!"
            ),
        },
        {
            "name": "f4_c_sha256_workers",
            "bundle": bundles["f4"],
            "mode": "files_map",
            "allowed_prefixes": ["_lib/c/sha256/", "_lib/c/timing/"],
            "prompt": (
                "Generate two clean C11 additions under `_lib/c/` (strict 7-bit ASCII, ZERO warnings under `gcc -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2`). "
                "Output ONLY a single valid JSON object with keys `files` and `summary` (no markdown fences). `files` must map these exact 4 paths:\n"
                "1. `_lib/c/sha256/sha256.h`: complete self-contained header-only FIPS 180-4 SHA-256 (`cat_sha256_ctx_t`, `cat_sha256_init`, `cat_sha256_update`, "
                "`cat_sha256_final`, `cat_sha256_bytes`, `cat_sha256_hex`) with include guard `CAT_CAS_SHA256_H`.\n"
                "2. `_lib/c/sha256/test_sha256.c`: tests NIST FIPS 180-4 KAT vectors: empty string (`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`), "
                "`'abc'` (`ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`), "
                "`'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'` (`248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1`), "
                "chunked streaming update parity, and 1-bit flip detection. Prints `SHA256_KAT_TESTS_PASS` and returns 0.\n"
                "3. `_lib/c/sha256/Makefile`: targets `all`, `test` (`./test_sha256`), `clean` (`rm -f test_sha256`). Use literal TAB characters for recipes!\n"
                "4. `_lib/c/timing/workers.c`: clean C11 implementation matching `_lib/c/timing/workers.h` (`worker_start`, `worker_stop_all`, `worker_join_all`), "
                "derived from `phase5_8_workers.c` in the bundle, with `cache_hammer_worker` and `integer_churn_worker` static helpers, using `lcg_next` from `rdtsc.h` "
                "and `aligned_alloc_touched`/`pin_to_core` from `custody.h`. Must compile cleanly with `-std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -pthread` "
                "with ZERO unused-parameter or sign-compare warnings."
            ),
        },
    ]

    if args.only:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["name"] in wanted]

    print(f"[Pass-2 Flash Swarm] Launching {len(jobs)} parallel DeepSeek v4.1 Flash workers...")
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            st = "OK" if res["ok"] else "FAIL"
            info = res.get("out") or f"files={len(res.get('files_written', []))}" if res["ok"] else f"errors={res.get('errors')}"
            print(f"  [{st}] {res['name']} ({res['sec']}s) {info}")

    dt = time.time() - t0
    ok_n = sum(1 for r in results if r["ok"])
    atomic_write(GEN / "swarm_pass2_report.json", json.dumps({"elapsed_s": round(dt, 1), "ok": ok_n, "total": len(results), "results": results}, indent=2) + "\n")
    print(f"[Pass-2 Flash Swarm] Done: {ok_n}/{len(results)} succeeded in {dt:.1f}s.")
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
