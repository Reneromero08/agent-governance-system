#!/usr/bin/env python3
"""apply_flash_thought_outputs.py - Unpack and validate the 4 All-THOUGHT Flash worker JSON bundles."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

REFACTOR_DIR = Path(__file__).resolve().parent
LAB = REFACTOR_DIR.parent
CC = LAB / "CAT_CAS"
GEN = CC / "SAVANT_PACK/_generated/swarm_thought_stage1"


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def format_maybe_json(val) -> str:
    if isinstance(val, (dict, list)):
        return json.dumps(val, indent=2) + "\n"
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
            return json.dumps(parsed, indent=2) + "\n"
        except json.JSONDecodeError:
            return val.rstrip() + "\n"
    return str(val) + "\n"


def main() -> int:
    # 1. W1: FORMULA crosswalks + FORMULA_MAP.md
    w1 = json.loads((GEN / "out_w1_formula_crosswalk.json").read_text(encoding="utf-8"))
    f1 = w1.get("files", {})
    froot = LAB / "FORMULA"
    for fname in ("Q_CROSSWALK.json", "ESTIMATOR_CROSSWALK.json"):
        if fname in f1:
            txt = format_maybe_json(f1[fname])
            json.loads(txt)  # assert valid JSON
            atomic_write(froot / fname, txt)
            print(f"[W1] wrote FORMULA/{fname} ({len(txt):,} B)")
    if "FORMULA_MAP.md" in f1:
        md = str(f1["FORMULA_MAP.md"]).rstrip() + "\n"
        atomic_write(froot / "FORMULA_MAP.md", md)
        print(f"[W1] wrote FORMULA/FORMULA_MAP.md ({len(md):,} B)")

    # 2. W2: EIGEN_BUDDY unified ROADMAP.md, HANDOFF.md, KNOWN_LIMITATIONS.md
    w2 = json.loads((GEN / "out_w2_eigen_holo_docs.json").read_text(encoding="utf-8"))
    f2 = w2.get("files", {})
    eb = LAB / "EIGEN_HOLO/eigen_buddy"
    for fname in ("ROADMAP.md", "HANDOFF.md", "KNOWN_LIMITATIONS.md"):
        if fname in f2:
            md = str(f2[fname]).rstrip() + "\n"
            atomic_write(eb / fname, md)
            print(f"[W2] wrote EIGEN_HOLO/eigen_buddy/{fname} ({len(md):,} B)")

    # 3. W3: Uniform PROJECT_CARD.json for all 11 peers
    w3 = json.loads((GEN / "out_w3_project_cards.json").read_text(encoding="utf-8"))
    cards = w3.get("cards", {})
    sibling_rows = []
    for rel_dir, card in sorted(cards.items()):
        pdir = LAB / rel_dir
        assert pdir.is_dir(), f"Target project dir missing for card: {pdir}"
        card_out = dict(card)
        card_out["path"] = rel_dir
        atomic_write(pdir / "PROJECT_CARD.json", json.dumps(card_out, indent=2) + "\n")
        print(f"[W3] wrote {rel_dir}/PROJECT_CARD.json (pillar={card_out.get('pillar')}, status={card_out.get('status')})")
        if rel_dir != "CAT_CAS":
            sibling_rows.append({
                "name": rel_dir,
                "pillar": card_out.get("pillar", ""),
                "status": card_out.get("status", ""),
                "front_door": f"{rel_dir}/{card_out.get('front_door', 'README.md')}".replace("//", "/"),
                "absorbed_from": card_out.get("absorbed_from", []),
                "one_line_purpose": card_out.get("one_line_purpose", ""),
                "cat_cas_bridge": "; ".join(card_out.get("bridges", [])[:2]),
            })
    atomic_write(
        LAB / "SIBLING_PROJECTS_INDEX.json",
        json.dumps({"schema": "thought_lab.siblings.v2", "layout": "5_doors", "projects": sibling_rows}, indent=2) + "\n",
    )
    print(f"[W3] updated SIBLING_PROJECTS_INDEX.json ({len(sibling_rows)} sibling cards)")

    # 4. W4: Shared THOUGHT/LAB/_lib/{formula,spectral,stats}.py + self-tests
    w4 = json.loads((GEN / "out_w4_shared_lib.json").read_text(encoding="utf-8"))
    f4 = w4.get("files", {})
    for fname in ("formula.py", "spectral.py", "stats.py"):
        if fname not in f4:
            raise RuntimeError(f"W4 missing {fname}")
        code = str(f4[fname]).rstrip() + "\n"
        ast.parse(code, filename=fname)
        dst = LAB / "_lib" / fname
        atomic_write(dst, code)
        res = subprocess.run([sys.executable, str(dst), "--self-test"], capture_output=True, text=True)
        print(f"[W4] {fname} --self-test rc={res.returncode}: {res.stdout.strip()}")
        if res.returncode != 0:
            raise RuntimeError(f"{fname} --self-test failed:\n{res.stderr}")

    print("[APPLY_FLASH] ALL 4 WORKER OUTPUTS LANDED & VERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
