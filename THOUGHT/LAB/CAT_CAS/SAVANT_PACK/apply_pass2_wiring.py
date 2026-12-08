#!/usr/bin/env python3
"""apply_pass2_wiring.py - Deterministically wire _lib/paths.py into runnable active/ & official d07 readers.

Fixes Savant Pass-2 blockers L1 & L2 without touching any frozen custody bundles
under active/small_wall_phase6/**/evidence/**:
  1. Rewires all 31 runnable wall_and_dynamics_audit/experiments/*.py scripts
     that hard-coded pre-refactor `HERE.parents[2]` / `HERE.parents[4]` / `7_decoder/...`
     to import `cat_cas_root`, `repo_root`, `resolve_path` from `_lib.paths`.
  2. Fixes `scaling_sweep.py` KeyError (`median_unconditional` / `p90_unconditional`).
  3. Rewires all 8 official `d07_pmu_carrier_tomography/official/*` `.tsv` readers
     to resolve moved bulk `.tsv` schedules via `_lib.paths.resolve_path()`.

Verifies `ast.parse()` and 100% pure ASCII on every modified file.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
CC = SCRIPT_DIR.parent

HELPER_SNIPPET = (
    "\n# --- CAT_CAS post-refactor path resolver (Pass 2) ---\n"
    "def _cat_cas_paths():\n"
    "    for _p in Path(__file__).resolve().parents:\n"
    "        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():\n"
    "            if str(_p) not in sys.path:\n"
    "                sys.path.insert(0, str(_p))\n"
    "            break\n"
    "    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path\n"
    "    return _cc_root, _repo_root, _resolve_path\n"
    "_cc_root, _repo_root, _resolve_path = _cat_cas_paths()\n"
)

D07_HELPER_SNIPPET = (
    "\n# --- CAT_CAS post-refactor data resolver (Pass 2) ---\n"
    "def _resolve_d07_tsv(path_obj: Path) -> Path:\n"
    "    if path_obj.exists():\n"
    "        return path_obj\n"
    "    import sys as _sys\n"
    "    for _p in Path(__file__).resolve().parents:\n"
    "        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():\n"
    "            if str(_p) not in _sys.path:\n"
    "                _sys.path.insert(0, str(_p))\n"
    "            from _lib.paths import resolve_path as _rp\n"
    "            return _rp(path_obj)\n"
    "    return path_obj\n"
)

# Longest-first legacy path rewrites inside wall_and_dynamics_audit/experiments/*.py
LEGACY_REWRITES = [
    (
        "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier/constraint_relational_trace_v1",
        "active/p_vs_np_constraint_trace/constraint_relational_trace_v1",
    ),
    (
        "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier",
        "active/small_wall_phase6/frontier_core",
    ),
    (
        "7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate",
        "baselines/b08_phase_bm_reference/phase6_construct_terminus",
    ),
    (
        "7_decoder/50_phase_bm_cpu/50_7_wall_and_dynamics_audit",
        "active/c_wall_0_dihedral/wall_and_dynamics_audit",
    ),
    (
        "7_decoder/50_phase_bm_cpu/50_5_10_encoding_wall",
        "active/c_wall_0_dihedral/encoding_wall_50_5_10",
    ),
    (
        "7_decoder/50_phase_bm_cpu/50_5_10_encoding_wall",
        "active/c_wall_0_dihedral/encoding_wall_50_5_10",
    ),
    (
        "7_decoder/50_phase_bm_cpu",
        "baselines/b08_phase_bm_reference/exp50_root",
    ),
    (
        "7_decoder/49_the_decoder",
        "baselines/b07_decoder_49",
    ),
]


def inject_after_imports(src: str, snippet: str, ensure_sys: bool = True) -> str:
    if "_cat_cas_paths" in src or "_resolve_d07_tsv" in src:
        return src
    lines = src.splitlines(keepends=True)
    # Find last top-level import or `from pathlib import Path` before HERE =
    insert_idx = 0
    in_doc = False
    doc_delim = ""
    for i, ln in enumerate(lines):
        s = ln.strip()
        if i == 0 and s.startswith("#!"):
            insert_idx = i + 1
            continue
        if not in_doc and (s.startswith('"""') or s.startswith("'''")):
            delim = s[:3]
            if s.count(delim) == 1:
                in_doc = True
                doc_delim = delim
            insert_idx = i + 1
            continue
        if in_doc:
            insert_idx = i + 1
            if doc_delim in s:
                in_doc = False
            continue
        if s.startswith("import ") or s.startswith("from "):
            insert_idx = i + 1
            continue
        if s == "" or s.startswith("#"):
            continue
        break
    prefix_imports = ""
    if ensure_sys and not re.search(r"^\s*import\s+sys\b", src, re.M):
        prefix_imports += "import sys\n"
    if not re.search(r"from\s+pathlib\s+import\s+.*\bPath\b", src):
        prefix_imports += "from pathlib import Path\n"
    lines.insert(insert_idx, prefix_imports + snippet + "\n")
    return "".join(lines)


def patch_wall_audit_scripts() -> List[str]:
    audit = json.loads((CC / "control/PATH_RESOLUTION_AUDIT.json").read_text(encoding="utf-8"))
    patched: List[str] = []
    for entry in audit.get("files", []):
        rel = entry.get("path", "")
        if not rel.startswith("active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/"):
            continue
        fp = CC / rel
        if not fp.is_file():
            continue
        orig = fp.read_text(encoding="utf-8")
        txt = inject_after_imports(orig, HELPER_SNIPPET, ensure_sys=True)

        # Fix depth-dependent HERE.parents[2] (was CAT_CAS) and HERE.parents[4] (was repo root)
        txt = txt.replace("HERE.parents[4]", "_repo_root()")
        txt = txt.replace("Path(HERE.parents[2])", "_cc_root()")
        txt = txt.replace("HERE.parents[2]", "_cc_root()")

        # Fix multi-line Path / joins like `"7_decoder" / "49_the_decoder"` or `"7_decoder" / "50_phase_bm_cpu"`
        txt = re.sub(
            r'"7_decoder"\s*/\s*"49_the_decoder"',
            '"baselines" / "b07_decoder_49"',
            txt,
        )
        txt = re.sub(
            r'"7_decoder"\s*/\s*"50_phase_bm_cpu"\s*/\s*"50_6_fixed_point_substrate"',
            '"baselines" / "b08_phase_bm_reference" / "phase6_construct_terminus"',
            txt,
        )
        txt = re.sub(
            r'"7_decoder/50_phase_bm_cpu/"\s*\n(\s*)"50_6_fixed_point_substrate/14_noncollapse_frontier/"\s*\n(\s*)"constraint_relational_trace_v1"',
            '"active/p_vs_np_constraint_trace/constraint_relational_trace_v1"',
            txt,
        )
        txt = re.sub(
            r'"THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/"\s*\n(\s*)"50_6_fixed_point_substrate/14_noncollapse_frontier/"\s*\n(\s*)"constraint_relational_trace_v1"',
            '"THOUGHT/LAB/CAT_CAS/active/p_vs_np_constraint_trace/constraint_relational_trace_v1"',
            txt,
        )
        txt = re.sub(
            r'"THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/"\s*\n(\s*)"14_noncollapse_frontier/constraint_relational_trace_v1"',
            '"THOUGHT/LAB/CAT_CAS/active/p_vs_np_constraint_trace/constraint_relational_trace_v1"',
            txt,
        )
        txt = re.sub(
            r'"THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate"\s*\n(\s*)"/14_noncollapse_frontier/constraint_relational_trace_v1"',
            '"THOUGHT/LAB/CAT_CAS/active/p_vs_np_constraint_trace/constraint_relational_trace_v1"',
            txt,
        )
        txt = re.sub(
            r'"THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate"\s*\n(\s*)/\s*"14_noncollapse_frontier/constraint_relational_trace_v1"',
            '"THOUGHT/LAB/CAT_CAS/active/p_vs_np_constraint_trace/constraint_relational_trace_v1"',
            txt,
        )

        for old_p, new_p in LEGACY_REWRITES:
            txt = txt.replace(old_p, new_p)

        # Fix flow_inversion.py relative ../../../../2_substrate_expansion after BASE moved
        txt = txt.replace(
            'BASE + "/../../../../2_substrate_expansion/07_quantum_simulator/v19_factoring_sat"',
            'str(_cc_root() / "2_substrate_expansion/07_quantum_simulator/v19_factoring_sat")',
        )

        # Fix vector_flow.py `repo = here.parents[...]` if present
        txt = txt.replace("here.parents[4]", "_repo_root()")

        # Fix scaling_sweep.py D12 KeyError (`median` -> `median_unconditional`, `p90` -> `p90_unconditional`)
        if fp.name == "scaling_sweep.py":
            txt = txt.replace("s['median']", "s['median_unconditional']")
            txt = txt.replace("s['p90']", "s['p90_unconditional']")

        if txt != orig:
            ast.parse(txt, filename=str(fp))
            assert txt.isascii(), f"Non-ASCII in {rel}"
            tmp = fp.with_suffix(".py.tmp")
            tmp.write_text(txt, encoding="utf-8")
            tmp.replace(fp)
            patched.append(rel)
    return patched


def patch_d07_official_readers() -> List[str]:
    official_files = [
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1/family10h_carrier_tomography_public.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1/family10h_carrier_tomography_target.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1_1_paired_dirty_probe/family10h_carrier_tomography_public.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_carrier_tomography_v1_1_paired_dirty_probe/family10h_carrier_tomography_target.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1/relation_spatial_target.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1/run_relation_spatial_pair_readout.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1_1_segmented/relation_spatial_target.py",
        "dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1_1_segmented/run_relation_spatial_pair_readout.py",
    ]
    patched: List[str] = []
    for rel in official_files:
        fp = CC / rel
        if not fp.is_file():
            continue
        orig = fp.read_text(encoding="utf-8")
        txt = inject_after_imports(orig, D07_HELPER_SNIPPET, ensure_sys=False)
        txt = txt.replace(
            'SCHEDULE_TSV = HERE / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv"',
            'SCHEDULE_TSV = _resolve_d07_tsv(HERE / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv")',
        )
        txt = txt.replace(
            'tsv_path = source_root / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv"',
            'tsv_path = _resolve_d07_tsv(source_root / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv")',
        )
        txt = txt.replace(
            'str(source_root / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv")',
            'str(_resolve_d07_tsv(source_root / "CARRIER_TOMOGRAPHY_PUBLIC_SCHEDULE.tsv"))',
        )
        txt = txt.replace(
            'SCHEDULE_TSV = HERE / "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv"',
            'SCHEDULE_TSV = _resolve_d07_tsv(HERE / "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv")',
        )
        txt = txt.replace(
            'source_root / "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv"',
            '_resolve_d07_tsv(source_root / "RELATION_SPATIAL_PUBLIC_SCHEDULE.tsv")',
        )
        if txt != orig:
            ast.parse(txt, filename=str(fp))
            assert txt.isascii(), f"Non-ASCII in {rel}"
            tmp = fp.with_suffix(".py.tmp")
            tmp.write_text(txt, encoding="utf-8")
            tmp.replace(fp)
            patched.append(rel)
    return patched


def main() -> int:
    w = patch_wall_audit_scripts()
    d = patch_d07_official_readers()
    print(f"[Pass 2 Wiring] Patched {len(w)} wall_and_dynamics_audit scripts and {len(d)} official d07 readers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
