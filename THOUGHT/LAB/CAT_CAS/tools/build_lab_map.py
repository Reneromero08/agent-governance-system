#!/usr/bin/env python3
"""Generate and check the Lab map, experiment ledger and sibling index.
Use --counts for a live inventory. The commit hook uses --check --staged.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import os
import sys
from pathlib import Path
from typing import Dict, List

TOOLS_DIR = Path(__file__).resolve().parent
CC = TOOLS_DIR.parent
LAB = CC.parent

IGNORE_WALK = {".lake", "__pycache__", ".git", "_generated", "target"}

ROLE_DESCRIPTIONS = {
    "active": {
        "birth_of_a_compass": (
            "[The Birth of a Compass](active/birth_of_a_compass/README.md)"
            " - choosing reversible probes for a question across coordinate frames"
        ),
        "birth_of_a_distinction": (
            "[The Birth of a Distinction](active/birth_of_a_distinction/README.md)"
            " - learning and reusing reversible phase measurements"
        ),
        "c_wall_0_dihedral": "50.14 fold, encoding wall (50_5_10), wall_and_dynamics_audit (E1-E235)",
        "c_wall_2_multitape": "moonshot_core/ C-Wall 0..4 search tree & immutable harness",
        "external_frontiers": "Exp 51 Poseidon, 61-63 live bounty lanes",
        "p_vs_np_constraint_trace": "constraint_relational_trace_v1 (public 3-CNF phase carrier)",
        "small_wall_phase6": "Phase 6B.6 software-entered lane (see PHASE6_AUTHORITY.json)",
    },
    "dormant_gold": {
        "d02_audio_phase_lane": "audio/waveform phase experiments + SILICON_PHONONIC_TARGET.md",
        "d04_physical_phase_carrier_p0": "P0 quartz phase-carrier build-readiness packet",
        "d07_pmu_carrier_tomography": "Family 10h tomography (official/ vs screens/ + orbit_coupling/; bulk >100 KB .tsv dumps in data/family10h_dumps/)",
        "d11_cross_substrate_transfer": "imported audio/CATVM verification evidence (140 exact dupes retired via SNAPSHOT_CANONICAL_POINTERS.json; 9 unique preserved)",
        "d12_jacobian_holonomy_bridge": "exact weighted fiber trace = #SAT (pushforward open)",
        "d13_class_b_pdn_screen": "repaired Class B PDN screen (deferred)",
        "d14_k10_voltage_tape": "K10 MSR + catalytic tape restoration",
        "d15_agesa_firmware": "AGESA no-op rebuild & P4 MSR tracing",
        "d18_boundary_program": "Phase 5.1..5.9 boundary scaling & geometry",
    },
    "primitives": {
        "p01_catalytic_tape": "50_3 ladder + 50_3b relational_carrier",
        "p02_phase_algebra": "milestones/ partitioned into 6 family subdirs + 5 growing_rotor_finite_field topic folders (see milestones/INDEX.md)",
        "p03_holo_runtime": "holo_runtime/ (schema 1.4.0) + 50_4 eigenbasis",
        "p03_qemu_phase_devices": "compiled Phase-QEMU V0..V13 devices (V13 = highest compiled gate)",
    },
    "baselines": {
        "b07_decoder_49": "49_the_decoder (extractive L4-5, wall localized)",
        "b08_phase_bm_reference": "phase6_construct_terminus (01-13 + TERMINUS.md) + exp50_root",
        "b09_catalytic_register_records": "n_stages/ (n1..n44, 2,163 Lean 4.35 theorems) + records_n*.json",
    },
    "archive": {
        "a01_deprecated_claims": "annotated overclaims (see archive/SALVAGE.md)",
        "a02_superseded_reports": "pre-pivot specs, superseded roadmaps (see archive/SALVAGE.md)",
        "a03_retired_frontiers": "phase_qemu_v14, gen5_sat_and_zk_killtest, phenom_phase_network",
    },
}


class Inputs:
    """Read either live paths or one snapshot of stage-zero blob IDs."""

    def __init__(self, entries=None):
        self.entries = entries
        if entries is not None:
            self.names = tuple(map(str, entries))

    @classmethod
    def staged(cls):
        # Respect GIT_INDEX_FILE, including Git's temporary index for commit --only.
        data = subprocess.check_output(["git", "ls-files", "--stage", "-z", "--", "."], cwd=LAB)
        entries = {}
        for row in data.split(b"\0"):
            if not row:
                continue
            meta, name = row.split(b"\t", 1)
            mode, oid, stage = meta.split()
            if stage != b"0":
                raise ValueError(f"Unmerged Lab path: {os.fsdecode(name)}")
            entries[LAB / os.fsdecode(name)] = (mode, oid)
        return cls(entries)

    def exists(self, path):
        return path.is_file() if self.entries is None else path in self.entries

    def text(self, path):
        if self.entries is None:
            return path.read_text(encoding="utf-8")
        mode, oid = self.entries[path]
        if mode not in (b"100644", b"100755"):
            raise ValueError(f"Expected an indexed regular file: {path}")
        blob = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=LAB)
        return blob.decode("utf-8").replace("\r\n", "\n")

    def records(self, folder, pattern):
        if self.entries is None:
            return sorted(folder.glob(pattern))
        return sorted(p for p in self.entries if p.parent == folder and p.match(pattern))

    def directories(self, parent):
        if self.entries is None:
            if not parent.is_dir():
                return []
            return sorted(p for p in parent.iterdir() if p.is_dir() and not p.is_symlink())
        prefix = str(parent) + os.sep
        return sorted({parent / name[len(prefix):].split(os.sep, 1)[0] for name in self.names
                       if name.startswith(prefix) and os.sep in name[len(prefix):]})

    def count(self, folder):
        if self.entries is None:
            return count_files(folder)
        prefix = str(folder) + os.sep
        return sum(1 for name in self.names if name.startswith(prefix)
                   and not IGNORE_WALK.intersection(name[len(prefix):].split(os.sep)[:-1]))


LIVE = Inputs()


def count_files(d: Path) -> int:
    total = 0
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if x not in IGNORE_WALK]
        total += len(files)
    return total


def load_neon_records(inputs=LIVE) -> List[Dict[str, str]]:
    base = CC / "baselines/b09_catalytic_register_records"
    out: List[Dict[str, str]] = []
    for p in inputs.records(base, "records_n*.json"):
        data = json.loads(inputs.text(p))
        for st in data.get("stages", []):
            out.append({
                "source": "neon_n1_n44",
                "id": st.get("dir", ""),
                "target": st.get("wall_target", ""),
                "status": st.get("status", ""),
                "finding": st.get("one_line_result", ""),
                "ceiling": st.get("obstruction_or_ceiling", ""),
            })
    return out


def load_wall_audit_records(inputs=LIVE) -> List[Dict[str, str]]:
    base = CC / "active/c_wall_0_dihedral/wall_and_dynamics_audit"
    out: List[Dict[str, str]] = []
    for p in inputs.records(base, "records_E*.json"):
        data = json.loads(inputs.text(p))
        for exp in data.get("experiments", []):
            out.append({
                "source": "wall_audit",
                "id": exp.get("id", ""),
                "target": "C-Wall 0",
                "status": exp.get("status", ""),
                "finding": exp.get("one_line_finding", ""),
                "ceiling": f"frame={exp.get('frame', 'unknown')}",
            })
    return out


def load_track_records(inputs=LIVE) -> List[Dict[str, str]]:
    ctrl = CC / "control"
    out: List[Dict[str, str]] = []
    for p in inputs.records(ctrl, "records_tracks_*.json"):
        data = json.loads(inputs.text(p))
        for exp in data.get("experiments", []):
            out.append({
                "source": "tracks_1_6",
                "id": exp.get("path", ""),
                "target": "Tracks 1-6",
                "status": exp.get("status", ""),
                "finding": exp.get("one_line_result", ""),
                "ceiling": exp.get("ceiling_or_obstruction", ""),
            })
    return out


def render_lab_map(tracks_count: int, neon_count: int, audit_count: int, *, inputs=LIVE) -> str:
    sib_json = LAB / "SIBLING_PROJECTS_INDEX.json"
    if inputs.exists(sib_json):
        projects = json.loads(inputs.text(sib_json)).get("projects", [])
        siblings = sorted({
            p["name"].split("/", 1)[0]
            for p in projects
            if isinstance(p.get("name"), str) and p["name"]
        } - {"CAT_CAS"})
    else:
        siblings = sorted(
            d.name for d in inputs.directories(LAB)
            if not d.name.startswith(".") and not d.name.startswith("_") and d.name != "CAT_CAS"
        )
    p6_auth = CC / "active/small_wall_phase6/PHASE6_AUTHORITY.json"
    p6_state = "software-entered (hardware Gate A blocked)"
    if inputs.exists(p6_auth):
        pa = json.loads(inputs.text(p6_auth))
        p6_state = f"{pa.get('entry_mode')} / {pa.get('gate_a_smoke_status')}"

    lines = [
        "# LAB MAP (CAT_CAS + THOUGHT/LAB)",
        "",
        "<!-- GENERATED BY tools/build_lab_map.py -- DO NOT HAND-EDIT -->",
        "",
        "**Paths:** All paths below are relative to `THOUGHT/LAB/` unless prefixed with `CAT_CAS/`.",
        f"**Indexed Records:** `{tracks_count}` Track 1-6 experiments + `{neon_count}` Neon stages (`n1..n44`) + `{audit_count}` Wall Audit experiments (`E1..E235`) in `CAT_CAS/control/EXPERIMENT_LEDGER.md`.",
        f"**Sibling Labs (`THOUGHT/LAB/`):** {', '.join(f'`{s}`' for s in siblings)}.",
        "",
        "For current file counts, run `python3 -B CAT_CAS/tools/build_lab_map.py --counts` from the Lab root.",
        "",
        "## The 5 Open Complexity Walls (Start Here)",
        "",
        "1. `CAT_CAS/THREE_WALLS_INDEX.md` -- 1-page canonical wall map (`C-Wall 0..4`)",
        "2. `CAT_CAS/active/c_wall_2_multitape/moonshot_core/TREE_LEDGER.md` -- pruned methods + open strikes",
        "3. `CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py` -- immutable unrestricted benchmark",
        "4. `CAT_CAS/control/EXPERIMENT_LEDGER.md` -- searchable do-not-repeat ledger",
        "",
        "- `C-Wall 0`  Dihedral HSP / lattice (beat Kuperberg `2^{O(sqrt n)}` / Regev 1-bit-LWE)",
        "- `C-Wall 1`  Directed `STCONN` (`O(n^{1-eps})` space & `poly(n)` time)",
        "- `C-Wall 2`  Multitape `DTIME(T) <= DSPACE(T^{1/2-eps})` (break `S_cat * S_clean = T`)",
        "- `C-Wall 3`  Adaptive / non-oblivious catalysis (`NC^2 <= CL`, `TreeEval in L`)",
        "- `C-Wall 4`  Weak ETH (`2^{O(n^{1-eps})}` SAT past `1 / sqrt(log n)`)",
        "",
    ]

    for role, title in [
        ("active", "## Active Campaigns (`CAT_CAS/active/`)"),
        ("dormant_gold", "## Dormant Gold (`CAT_CAS/dormant_gold/` -- First-Class Peer, Do NOT Delete)"),
        ("primitives", "## Reusable Primitives (`CAT_CAS/primitives/` & `CAT_CAS/_lib/`)"),
        ("baselines", "## Trusted Baselines (`CAT_CAS/baselines/` & Shallow Tracks `1..6`)"),
        ("archive", "## Archive (`CAT_CAS/archive/` -- See `archive/SALVAGE.md`)"),
    ]:
        rdir = CC / role
        lines.append(title)
        lines.append("")
        for child in inputs.directories(rdir):
            if child.name.startswith("."):
                continue
            desc = ROLE_DESCRIPTIONS.get(role, {}).get(child.name, "")
            if role == "active" and child.name == "small_wall_phase6":
                desc = f"Phase 6B.6 ({p6_state})"
            entry = f"- `CAT_CAS/{role}/{child.name}/`"
            lines.append(f"{entry} -- {desc}" if desc else entry)
        lines.append("")

    lines.extend([
        "## Control, Shared Libraries, Bulk Data & Pinned Contracts",
        "",
        "- `CAT_CAS/_lib/` -- shared Python (`no_smuggle_gate.py`, `holo_schema.py`, `evidence_custody.py`), C11 timing/custody/lock-in (`_lib/c/timing/`), unified dual-lane harness (`_lib/audio/`), Phase-QEMU common contract (`_lib/qemu/`), and zero-Mathlib Lean 4 package (`_lib/lean/`)",
        "- `CAT_CAS/data/` -- separated bulk measurement dumps (`data/family10h_dumps/`, 435 MB `.tsv`, see `data/INDEX.md`)",
        "- `CAT_CAS/docs/essays/` -- narrative essays (`MANIFESTO.md`, `THE_ALGORITHM_IS_DEAD.md`, `CAT_CAS_OS.md`)",
        "- `CAT_CAS/control/` -- `MOVE_LEDGER.json`, `MOVE_LEDGER_TIER_A.json`, `path_aliases.json`, `EXPERIMENT_LEDGER.md`, `claim_ledger/ROADMAP_3_VERIFIED.md`, `lessons/`, `capability_graph.json`",
        "- `CAT_CAS/tools/` -- `lab_gate.py`, `moonshot_lint.py`, `frame_lint.py`, `canon_lint.py`, `build_lab_map.py`",
        "- **Pinned NO-MOVE contracts:** `CAT_CAS/3_physics_complexity/16_catalytic_27b_inference/gemini_update/qwen_0.5b/` and `CAT_CAS/4_holographic/33_mera_compression/_analytic_merged.holo`",
        "",
        "## Already Refuted or Closed (Do Not Repeat)",
        "",
        "- Public even data cannot yield orientation bit (6 sensors + phase cavity `FAIL_CHANCE`; `baselines/b08_phase_bm_reference/phase6_construct_terminus/TERMINUS.md`).",
        "- `17_temporal_bootstrap` (pre-seeded SAT answer); `25_lattice_holography` (toy scale); `31_graph_isomorphism` (spectrum-bounded).",
        "- `34_zeta_eigenbasis` proof claims & `43_phase_math` Millennium claims (model-level/tautology; see `control/claim_ledger/ROADMAP_3_VERIFIED.md`).",
        "- Phenom runtime undervolt clamped; passive Kuramoto/MESI exhausted (`archive/a03_retired_frontiers/phenom_phase_network/`).",
        "- Phase 5.10 encoding wall: no retained electrical basin under randomization (`active/c_wall_0_dihedral/encoding_wall_50_5_10/REPORT_PHASE5_10.md`).",
        "- GEN5 does not beat Kissat (`21/50` vs `31/50`) & `n10_t2` ZK audit killed (`archive/a03_retired_frontiers/gen5_sat_and_zk_killtest/`).",
        "- `phase_qemu_v14` superseded (`archive/a03_retired_frontiers/phase_qemu_v14/`); `MODEL_TESTS/kimi-K2.5/q51` not established.",
        "",
    ])
    return "\n".join(lines)


def render_experiment_ledger(
    tracks: List[Dict[str, str]],
    neon: List[Dict[str, str]],
    audit: List[Dict[str, str]],
) -> str:
    total = len(tracks) + len(neon) + len(audit)
    lines = [
        "# CAT_CAS Master Experiment & Stage Ledger",
        "",
        "<!-- GENERATED BY tools/build_lab_map.py -- DO NOT HAND-EDIT -->",
        "",
        f"Total indexed entries: **{total}** (`{len(tracks)}` Track 1-6 experiments + `{len(neon)}` Neon `n1..n44` stages + `{len(audit)}` Wall Audit `E1..E235` experiments).",
        "Grep this file BEFORE launching any new probe so closed/pruned branches are never repeated.",
        "",
        "## 1. Foundational & Domain Tracks (`1_foundations` .. `6_frontier_phases`)",
        "",
        "| Experiment | Status | 1-Line Substance | Ceiling / Obstruction |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for r in tracks:
        f = r["finding"].replace("|", "/")[:180]
        c = r["ceiling"].replace("|", "/")[:160]
        lines.append(f"| `{r['id']}` | `{r['status']}` | {f} | {c} |")

    lines.extend([
        "",
        "## 2. Neon Catalytic Register Stages (`n1..n44`)",
        "",
        "| Stage | Wall | Status | Key Result | Ceiling / Obstruction |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ])
    for r in neon:
        f = r["finding"].replace("|", "/")[:180]
        c = r["ceiling"].replace("|", "/")[:160]
        lines.append(f"| `{r['id']}` | {r['target']} | `{r['status']}` | {f} | {c} |")

    lines.extend([
        "",
        "## 3. Wall & Dynamics Audit (`E1..E235`)",
        "",
        "| Exp | Frame | Status | 1-Line Finding |",
        "| :--- | :--- | :--- | :--- |",
    ])
    for r in audit:
        f = r["finding"].replace("|", "/")[:200]
        fr = r["ceiling"].replace("frame=", "")
        lines.append(f"| `{r['id']}` | `{fr}` | `{r['status']}` | {f} |")
    lines.append("")
    return "\n".join(lines)


def render_thought_lab_index(tracks_n: int, neon_n: int, audit_n: int, *, inputs=LIVE) -> str:
    sib_json = LAB / "SIBLING_PROJECTS_INDEX.json"
    projects = []
    if inputs.exists(sib_json):
        projects = json.loads(inputs.text(sib_json)).get("projects", [])
    lines = [
        "# THOUGHT/LAB Master Index (`LAB_INDEX.md`)",
        "",
        "<!-- GENERATED BY CAT_CAS/tools/build_lab_map.py -- DO NOT HAND-EDIT -->",
        "",
        "Single top-level navigation door across the **5 research doors** (`CAT_CAS/`, `ORACLE/`, `FORMULA/`, `EIGEN_HOLO/`, `AGENTS/`) plus shared infrastructure (`_lib/`, `_schemas/`, `_archive/`, `_refactor/`) unifying all 19 former `THOUGHT/` projects.",
        "",
        "## Door 1 -- Primary Research Engine (`CAT_CAS/` + `ORACLE/`)",
        "",
        f"- **`CAT_CAS/`** -- Catalytic & phase-native compute lab (`{tracks_n}` Track 1-6 + `{neon_n}` Neon `n1..n44` + `{audit_n}` Wall Audit `E1..E235` = **{tracks_n + neon_n + audit_n} indexed records**).",
        "  - Boot map: `CAT_CAS/LAB_MAP.md` | Project card: `CAT_CAS/PROJECT_CARD.json`",
        "  - Open walls: `CAT_CAS/THREE_WALLS_INDEX.md` (`C-Wall 0..4`)",
        "  - Searchable ledger: `CAT_CAS/control/EXPERIMENT_LEDGER.md`",
        "  - Dormant gold & salvage: `CAT_CAS/dormant_gold/ATLAS.md` | `CAT_CAS/archive/SALVAGE.md`",
        "",
        "## Doors 2-5 -- Sibling Pillars & Absorbed Projects",
        "",
        "| Pillar | Project Path | Status | Front Door | Absorbed From | Purpose |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for p in sorted(projects, key=lambda x: (x.get("pillar", ""), x.get("name", ""))):
        pil = p.get("pillar", "")
        name = p.get("name", "")
        st = p.get("status", "")
        fd = p.get("front_door", "")
        abs_from = ", ".join(p.get("absorbed_from", [])) or "--"
        purp = p.get("one_line_purpose", "").replace("|", "/")[:140]
        lines.append(f"| `{pil}` | `{name}/` | `{st}` | `{fd}` | {abs_from} | {purp} |")

    lines.extend([
        "",
        "## Shared Cross-Lab Infrastructure & History",
        "",
        "- `_lib/` -- `env_paths.py`, `receipt.py`, `formula.py`, `spectral.py`, `stats.py`, and single vendored `qgt_lib/`",
        "- `_schemas/` -- `VERDICT_SCHEMA.md`, `CLAIM_STATUS.md`, `RECEIPT_SCHEMA.md`, `MEMORY_RECORD.md`",
        "- `_archive/` -- `mcp_experimental/` (superseded by `CAPABILITY/MCP/server.py`) and `system_evolution/` (unstarted Phase 10 stub)",
        "- `_refactor/` -- `ABSORPTION_LEDGER.json`, `DUPLICATE_LEDGER.json`, `PINNED_CONTRACT_REFS.json`, `path_aliases.json`, `check_pinned_contracts.py`",
        "",
    ])
    return "\n".join(lines)


def documents(inputs):
    tracks = load_track_records(inputs)
    neon = load_neon_records(inputs)
    audit = load_wall_audit_records(inputs)
    sizes = len(tracks), len(neon), len(audit)
    targets = {
        CC / "LAB_MAP.md": render_lab_map(*sizes, inputs=inputs),
        CC / "control/EXPERIMENT_LEDGER.md": render_experiment_ledger(tracks, neon, audit),
    }
    if inputs.exists(LAB / "SIBLING_PROJECTS_INDEX.json"):
        targets[LAB / "LAB_INDEX.md"] = render_thought_lab_index(*sizes, inputs=inputs)
    return targets


def stale_documents(inputs):
    return {p: text for p, text in documents(inputs).items()
            if not inputs.exists(p) or inputs.text(p) != text}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check navigation documents (default)")
    mode.add_argument("--write", action="store_true", help="Update stale documents only")
    mode.add_argument("--counts", action="store_true", help="Print file counts without writing the map")
    parser.add_argument("--staged", action="store_true", help="Read inputs and documents from Git's index")
    args = parser.parse_args(argv)
    if args.staged and args.write:
        parser.error("Use --write on the working tree and stage the intended documents")
    inputs = Inputs.staged() if args.staged else LIVE
    if args.counts:
        for role in ROLE_DESCRIPTIONS:
            for child in inputs.directories(CC / role):
                if not child.name.startswith("."):
                    print(f"{inputs.count(child):>7}  {child.relative_to(LAB)}")
        return 0
    stale = stale_documents(inputs)
    for path, content in stale.items():
        label = path.relative_to(LAB).as_posix()
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(content, encoding="utf-8")
            tmp.replace(path)
            print(f"[build_lab_map] wrote {label} ({len(content):,d} B)")
        else:
            hint = " and stage the intended updates" if args.staged else ""
            print(f"[build_lab_map] STALE: {label} (run build_lab_map.py --write{hint})")
    if stale and not args.write:
        return 1
    print("[build_lab_map] OK (staged)" if args.staged else "[build_lab_map] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
