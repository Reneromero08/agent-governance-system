#!/usr/bin/env python3
"""run_flash_swarm_thought.py - 4-worker DeepSeek v4.1 Flash semantic laborer swarm for All-THOUGHT refactor.

Strictly executes Savant's already-decided blueprint (zero architectural guessing,
isolated sandbox_cwd, pure 7-bit ASCII JSON/files):
  - W1 (w1_formula_crosswalk): FORMULA Q01..Q57 crosswalk + Df/sigma crosswalk + FORMULA_MAP.md
  - W2 (w2_eigen_holo_docs): EIGEN_BUDDY unified ROADMAP.md/HANDOFF.md/KNOWN_LIMITATIONS.md + HOLO ROADMAP_2 historical note
  - W3 (w3_project_cards): Uniform 20-line PROJECT_CARD.json for all 11 peer homes across the 5 doors
  - W4 (w4_shared_lib): THOUGHT/LAB/_lib/{formula.py,spectral.py,stats.py} (pure stdlib/numpy + --self-test)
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

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
THOUGHT = LAB.parent
CC = LAB / "CAT_CAS"
GEN = CC / "SAVANT_PACK/_generated/swarm_thought_stage1"
SANDBOX_CWD = GEN / "sandbox_cwd"
SAVANT_BP = CC / "SAVANT_PACK/_generated/SAVANT_THOUGHT_BRAIN_SYNTHESIS.md"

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
        "\u0398": "Theta", "\u2020": "+", "\u00b0": " deg", "\u2207": "grad_",
        "\u03c3": "sigma", "\u03b1": "alpha",
    }
    for k, v in repls.items():
        text = text.replace(k, v)
    return text.encode("ascii", errors="ignore").decode("ascii")


def strip_code_fences(text: str) -> str:
    s = text.strip()
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", s, re.DOTALL)
    return m.group(1).strip() if m else s


def read_slice(path: Path, max_chars: int = 30000) -> str:
    if not path.is_file():
        return f"(missing: {path.name})"
    raw = path.read_text(encoding="utf-8", errors="replace")
    return raw[:max_chars] + ("\n... [truncated]\n" if len(raw) > max_chars else "")


def build_bundles() -> Dict[str, Path]:
    GEN.mkdir(parents=True, exist_ok=True)
    SANDBOX_CWD.mkdir(parents=True, exist_ok=True)
    bp_lines = SAVANT_BP.read_text(encoding="utf-8").splitlines()

    # W1: FORMULA crosswalk + FORMULA_MAP.md
    froot = LAB / "FORMULA"
    b1_parts = [
        "# SAVANT FORMULA BLUEPRINT (Section 3)\n" + "\n".join(bp_lines[433:594]),
        "\n# FORMULA/v2_3/_meta/questions.yaml\n" + read_slice(froot / "v2_3/_meta/questions.yaml", 35000),
        "\n# FORMULA/v2_3/VARIABLES.md\n" + read_slice(froot / "v2_3/VARIABLES.md", 15000),
        "\n# FORMULA/v2_3/PREDICTIONS.md\n" + read_slice(froot / "v2_3/PREDICTIONS.md", 15000),
        "\n# FORMULA/v1/V1_AUDIT_LEDGER.md\n" + read_slice(froot / "v1/V1_AUDIT_LEDGER.md", 15000),
        "\n# FORMULA/v2_2/INDEX.md\n" + read_slice(froot / "v2_2/INDEX.md", 15000),
        "\n# FORMULA/v4/INDEX.md\n" + read_slice(froot / "v4/INDEX.md", 15000),
    ]
    b1 = GEN / "bundle_w1_formula.md"
    atomic_write(b1, "\n".join(b1_parts))

    # W2: EIGEN_BUDDY + HOLO roadmap/handoff consolidation
    eb = LAB / "EIGEN_BUDDY"
    b2_parts = [
        "# SAVANT EIGEN_BUDDY & HOLO BLUEPRINT (Sections 4.1-4.3)\n" + "\n".join(bp_lines[596:655]),
        "\n# EIGEN_BUDDY/FINAL_REPORT.md\n" + read_slice(eb / "FINAL_REPORT.md", 18000),
        "\n# EIGEN_BUDDY/IMPLEMENTATION_ISSUES.md\n" + read_slice(eb / "IMPLEMENTATION_ISSUES.md", 15000),
        "\n# EIGEN_BUDDY/ROADMAP_2_4.md\n" + read_slice(eb / "ROADMAP_2_4.md", 15000),
        "\n# EIGEN_BUDDY/HANDOFF_V2.md\n" + read_slice(eb / "HANDOFF_V2.md", 15000),
        "\n# EIGEN_BUDDY/distill/HANDOFF.md (head)\n" + read_slice(eb / "distill/HANDOFF.md", 12000),
    ]
    b2 = GEN / "bundle_w2_eigen_holo.md"
    atomic_write(b2, "\n".join(b2_parts))

    # W3: Uniform PROJECT_CARD.json for all 11 peer homes
    b3_parts = [
        "# SAVANT 19-PROJECT ARCHITECTURE BLUEPRINT (Sections 1, 2, 4)\n" + "\n".join(bp_lines[0:435]),
        "\n# SAVANT SIBLING SUMMARY (Section 4.10)\n" + "\n".join(bp_lines[758:775]),
        "\n# ARCHITECTURAL TARGET TREE (5 DOORS)\n"
        "THOUGHT/LAB/CAT_CAS\n"
        "THOUGHT/LAB/ORACLE\n"
        "THOUGHT/LAB/FORMULA\n"
        "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy\n"
        "THOUGHT/LAB/EIGEN_HOLO/holo\n"
        "THOUGHT/LAB/AGENTS/commonsense\n"
        "THOUGHT/LAB/AGENTS/feral_resident\n"
        "THOUGHT/LAB/AGENTS/cat_chat\n"
        "THOUGHT/LAB/AGENTS/turbo_swarm\n"
        "THOUGHT/LAB/AGENTS/model_tests\n"
        "THOUGHT/LAB/AGENTS/market_bot\n",
    ]
    b3 = GEN / "bundle_w3_project_cards.md"
    atomic_write(b3, "\n".join(b3_parts))

    # W4: Cross-lab _lib/{formula,spectral,stats}.py
    b4_parts = [
        "# SAVANT LAYER 1 _LIB SPEC (Sections 3.5 & 6.2)\n" + "\n".join(bp_lines[507:531] + ["\n"] + bp_lines[1004:1028]),
        "\n# FORMULA/v2/shared/formula.py\n" + read_slice(froot / "v2/shared/formula.py", 20000),
    ]
    b4 = GEN / "bundle_w4_shared_lib.md"
    atomic_write(b4, "\n".join(b4_parts))

    return {"w1": b1, "w2": b2, "w3": b3, "w4": b4}


def run_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    name = job["name"]
    bundle: Path = job["bundle"]
    prompt: str = job["prompt"]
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

    clean_text = to_ascii(raw_text)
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
                return {"name": name, "ok": False, "sec": round(dt, 1), "errors": [f"invalid json: {exc2}"]}
        else:
            raw_fail = GEN / f"failed_{name}.txt"
            atomic_write(raw_fail, clean_text)
            return {"name": name, "ok": False, "sec": round(dt, 1), "errors": ["no json object"]}

    out_json = GEN / f"out_{name}.json"
    atomic_write(out_json, json.dumps(parsed, indent=2) + "\n")
    return {"name": name, "ok": True, "sec": round(dt, 1), "out": str(out_json.name), "keys": list(parsed.keys()), "tokens": meta.get("tokens", {})}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-worker Flash semantic labor swarm for All-THOUGHT refactor.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()

    bundles = build_bundles()
    jobs = [
        {
            "name": "w1_formula_crosswalk",
            "bundle": bundles["w1"],
            "prompt": (
                "Execute Savant's FORMULA blueprint (Section 3) verbatim. Output ONLY one valid strict-ASCII JSON object "
                "(no markdown fences; use single quotes inside strings) with keys `files` and `summary`. "
                "`files` must map these 3 keys to complete, clean string contents:\n"
                "1. `Q_CROSSWALK.json`: valid JSON string mapping all 57 questions (Q01..Q57) from v2_3/_meta/questions.yaml with fields "
                "`id`, `slug`, `v2_3_status` ('OPEN'), `v2_3_hypothesis`, `v2_2_status`, `v1_note`, `meaning_drift` (note e.g. Q47 drift and Q49 negative control).\n"
                "2. `ESTIMATOR_CROSSWALK.json`: valid JSON string reconciling the 5 Df definitions (activation 1.7, BERT 22, 8e/0.5 43.5, protein 45, HistWords 58) "
                "and the 2 sigma definitions (Feistel 2^-h vs embedding noise floor) with `symbol`, `estimator`, `object`, `typical_value`, `do_not_conflate_note`.\n"
                "3. `FORMULA_MAP.md`: clean ASCII Markdown containing all 9 sections required by Savant Section 3.7 (overview, authority ladder with v2_3 on top "
                "and v4 as empirical baseline using HARDENING_RESULTS alpha~0.66, chronological lineage table, summary of the 10-row contradiction ledger, "
                "Df/sigma crosswalk summary, data/INDEX.md + _lib/ pointers, do-not-cite list, pinned external refs, and current campaigns)."
            ),
        },
        {
            "name": "w2_eigen_holo_docs",
            "bundle": bundles["w2"],
            "prompt": (
                "Execute Savant's EIGEN_BUDDY consolidation blueprint (Section 4.1) verbatim. Output ONLY one valid strict-ASCII JSON object "
                "(no markdown fences; use single quotes inside strings) with keys `files` and `summary`. "
                "`files` must map these 3 keys to complete, clean ASCII Markdown strings:\n"
                "1. `ROADMAP.md`: one unified honest roadmap for EIGEN_HOLO/eigen_buddy/ consolidating ROADMAP.md..ROADMAP_2_4.md (noting older roadmaps "
                "are archived in _archive/roadmaps/, noting absorption of EIGEN_ALIGNMENT into alignment/ & vector_communication/ and VECTOR_ELO invariant_search, "
                "and reconciling forward-only Hebbian stall vs backprop requirement).\n"
                "2. `HANDOFF.md`: one concise consolidated handoff replacing HANDOFF.md + HANDOFF_V2.md (pointing distill/ artifacts to EIGEN_HOLO/holo/weights/).\n"
                "3. `KNOWN_LIMITATIONS.md`: honest record distilled from IMPLEMENTATION_ISSUES.md reconciling 'PERMANENTLY SEALED' claims against open failures "
                "(multiplication collapse 33%, 0% unseen-moduli generalization, Df noise collapse, zero-shot Core near-zero output, unread si = Im(Q K+) odd readout)."
            ),
        },
        {
            "name": "w3_project_cards",
            "bundle": bundles["w3"],
            "prompt": (
                "Generate uniform machine-readable PROJECT_CARD.json objects for ALL 11 peer projects in the new 5-door THOUGHT/LAB/ architecture. "
                "Output ONLY one valid strict-ASCII JSON object (no markdown fences; use single quotes inside strings) with key `cards` mapping each exact "
                "LAB-relative project path (`CAT_CAS`, `ORACLE`, `FORMULA`, `EIGEN_HOLO/eigen_buddy`, `EIGEN_HOLO/holo`, `AGENTS/commonsense`, "
                "`AGENTS/feral_resident`, `AGENTS/cat_chat`, `AGENTS/turbo_swarm`, `AGENTS/model_tests`, `AGENTS/market_bot`) to an object with exact fields: "
                "`id`, `pillar` (one of 'P1_CATALYTIC', 'P2_FORMULA', 'P3_EIGEN_HOLO', 'P4_AGENTS'), `status` ('ANCHOR_ACTIVE', 'ACTIVE_FRONTIER', 'DORMANT_GOLD', "
                "'FUNCTIONAL_PROTOTYPE', 'VERIFIED_BASELINE', 'APPLIED_EXPERIMENT'), `front_door` (relative to project dir), `absorbed_from` (list of former project names), "
                "`one_line_purpose`, `honest_limitations`, `do_not_cite` (list of short strings), `bridges` (list of short strings)."
            ),
        },
        {
            "name": "w4_shared_lib",
            "bundle": bundles["w4"],
            "prompt": (
                "Generate 3 clean, self-contained, pure-stdlib Python 3 shared modules for `THOUGHT/LAB/_lib/` following Savant Sections 3.5 & 6.2 "
                "(STRICTLY pure Python stdlib -- zero numpy/scipy required so they run in any venv; strict 7-bit ASCII; each module MUST have a `--self-test` CLI "
                "that prints `<MODULE>_SELF_TEST_PASS` and exits 0). Output ONLY one valid JSON object with keys `files` and `summary`. `files` must map:\n"
                "1. `formula.py`: core non-v2_3 analysis helpers (`r_simple(E, grad_s, sigma, df)`, `r_full(...)`, `feistel_sigma(h_bits)` -> `2**-h`, "
                "`check_prime_rule_caller()` warning header noting NEVER import into FORMULA/active/v2_3/ verdict verifiers).\n"
                "2. `spectral.py`: exact spectral helpers (`participation_ratio(eigenvalues)`, `cumulative_variance_curve(eigenvalues)`, "
                "`effective_rank_at_threshold(eigenvalues, threshold=0.95)`, `power_law_alpha(eigenvalues)`).\n"
                "3. `stats.py`: deterministic seeded statistics (`bootstrap_ci(values, n_boot=500, alpha=0.05, seed=0)`, "
                "`permutation_pvalue(a, b, n_perm=500, seed=0)`, `spearman_corr(x, y)`, `benjamini_hochberg(pvals)`)."
            ),
        },
    ]

    if args.only:
        wanted = set(args.only)
        jobs = [j for j in jobs if j["name"] in wanted]

    print(f"[All-THOUGHT Flash Swarm] Launching {len(jobs)} parallel DeepSeek v4.1 Flash workers...")
    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            st = "OK" if res["ok"] else "FAIL"
            info = res.get("out") if res["ok"] else res.get("errors")
            print(f"  [{st}] {res['name']} ({res['sec']}s) {info}")

    dt = time.time() - t0
    ok_n = sum(1 for r in results if r["ok"])
    atomic_write(GEN / "swarm_thought_report.json", json.dumps({"elapsed_s": round(dt, 1), "ok": ok_n, "total": len(results), "results": results}, indent=2) + "\n")
    print(f"[All-THOUGHT Flash Swarm] Done: {ok_n}/{len(results)} succeeded in {dt:.1f}s.")
    return 0 if ok_n == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
