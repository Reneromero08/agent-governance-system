#!/usr/bin/env python3
"""formalgen_gate_v41.py - Real THOUGHT/LAB/FORMALGEN + Lean 4.35 Gatekeeper for CatOS v4.1.

Strictly read-only import of THOUGHT/LAB/FORMALGEN (zero edits to FORMALGEN).
No self-modifying weight update or Tenant-5 operator compilation is permitted inside
CatOS v4.1 unless the real FormalGenPipeline certifies the mechanism/chain with a
verified Lean 4.35 kernel certificate and canonical `thought.catalytic_receipt.v1` receipt!
"""
from __future__ import annotations

import copy
import dataclasses
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
FORMALGEN_DIR = LAB_ROOT / "FORMALGEN"
WALL_BRIDGE_DIR = LAB_ROOT / "CAT_CAS" / "active" / "compass_wall_bridge"

if str(FORMALGEN_DIR) not in sys.path:
    sys.path.insert(0, str(FORMALGEN_DIR))

from corpus.lab_mechanisms import (  # noqa: E402
    NEGATIVE_CONTROLS,
    get_mechanism_by_id,
)
from formalgen.loader import mechanism_from_json  # noqa: E402
from formalgen.pipeline import FormalGenPipeline  # noqa: E402
from formalgen.schema import FieldSpec, MechanismRecord, ObjectSpec  # noqa: E402
from formalgen.typing_and_feasibility import (  # noqa: E402
    check_joint_feasibility,
    match_object_interfaces,
)


class FormalGenGateV41:
    """Fail-closed Lean 4.35 + rational feasibility + catalytic receipt gate."""

    def __init__(self) -> None:
        self.pipe = FormalGenPipeline()
        self.certified_receipts: Dict[str, Dict[str, Any]] = {}

    def certify_mechanism_file(self, mech_path: Path) -> Dict[str, Any]:
        """Register & Lean-certify a real *.mechanism.json file; fail closed on any error."""
        t0 = time.perf_counter()
        mech = mechanism_from_json(mech_path)
        return self.certify_mechanism_record(mech, source_label=str(mech_path.name), t0=t0)

    def certify_corpus_mechanism(self, mech_id: str) -> Dict[str, Any]:
        """Register & Lean-certify a named Lab mechanism from FORMALGEN corpus."""
        t0 = time.perf_counter()
        if mech_id in self.certified_receipts:
            return dict(self.certified_receipts[mech_id])
        mech = get_mechanism_by_id(mech_id)
        return self.certify_mechanism_record(mech, source_label=mech_id, t0=t0)

    def certify_mechanism_record(
        self,
        mech: MechanismRecord,
        source_label: str = "",
        t0: Optional[float] = None,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter() if t0 is None else t0
        if mech.mechanism_id in self.certified_receipts:
            return dict(self.certified_receipts[mech.mechanism_id])
        rec = self.pipe.register_mechanism(mech, parent_receipt_hash=self.pipe.last_receipt_hash)
        lean_st = str(rec.lean_certification.get("status", "failed"))
        lean_scope = str(rec.lean_certification.get("scope", "none"))
        receipt_hash = str(rec.canonical_receipt.get("receipt_hash", ""))
        accepted = bool(rec.accepted and lean_st == "lean_kernel_verified" and len(receipt_hash) == 64)
        out = {
            "mechanism_id": mech.mechanism_id,
            "source": source_label or mech.mechanism_id,
            "accepted": accepted,
            "lean_status": lean_st,
            "lean_scope": lean_scope,
            "record_sha256": rec.record_sha256,
            "receipt_hash": receipt_hash,
            "source_review_passed": bool(rec.source_review.passed),
            "issues": list(rec.source_review.issues),
            "wall_seconds": round(time.perf_counter() - t_start, 3),
        }
        if accepted:
            self.certified_receipts[mech.mechanism_id] = dict(out)
        return out

    def certify_chain(self, mech_ids: Sequence[str]) -> Dict[str, Any]:
        """Certify an ordered compositional chain through FormalGenPipeline + Lean 4.35."""
        t0 = time.perf_counter()
        for mid in mech_ids:
            if mid not in self.certified_receipts:
                r = self.certify_corpus_mechanism(mid)
                if not r["accepted"]:
                    return {
                        "chain_id": " -> ".join(mech_ids),
                        "certified": False,
                        "reason": f"Member mechanism rejected: {mid}",
                        "wall_seconds": round(time.perf_counter() - t0, 3),
                    }
        ch = self.pipe.certify_chain(list(mech_ids), parent_receipt_hash=self.pipe.last_receipt_hash)
        receipt = ch.get("canonical_receipt") or {}
        receipt_hash = str(receipt.get("receipt_hash", ""))
        cert_sha = str(ch.get("chain_certificate_sha256") or "")
        certified = bool(ch.get("certified") and len(cert_sha) == 64 and len(receipt_hash) == 64)
        return {
            "chain_id": ch["chain_id"],
            "mechanisms": list(mech_ids),
            "certified": certified,
            "reason": ch.get("reason"),
            "chain_certificate_sha256": cert_sha,
            "receipt_hash": receipt_hash,
            "wall_seconds": round(time.perf_counter() - t0, 3),
        }

    def audit_negative_controls(self) -> Dict[str, Any]:
        """Verify 100% fail-closed rejection on FORMALGEN's 3 real traps + a forged witness mechanism."""
        results: List[Dict[str, Any]] = []

        # 1..3. Iterate directly over FORMALGEN's official NEGATIVE_CONTROLS registry!
        for mech_id, src_obj_id, trap_obj_id, trap_kind in NEGATIVE_CONTROLS:
            m = get_mechanism_by_id(mech_id)
            omap = m.object_map()
            src_obj = omap[src_obj_id]
            trap_obj = omap[trap_obj_id]
            t_rep = match_object_interfaces(src_obj, trap_obj)
            if trap_kind == "typing":
                results.append({
                    "trap": trap_obj_id,
                    "rejected": not bool(t_rep.all_required_filled),
                    "detail": f"unfilled={list(t_rep.unfilled_required)} typed={t_rep.typed_matches}",
                })
            else:
                f_rep = check_joint_feasibility(src_obj, trap_obj, t_rep.matched_bindings)
                results.append({
                    "trap": trap_obj_id,
                    "rejected": not bool(f_rep.feasible),
                    "detail": str(f_rep.reason or "infeasible_joint_constraints"),
                })

        # 4. Forged witness mechanism: out-of-bounds witness MUST be rejected by FormalGenPipeline!
        forged_base = mechanism_from_json(WALL_BRIDGE_DIR / "cw02_dihedral_commutator_audit.mechanism.json")
        bad_objs = []
        for obj in forged_base.objects:
            if obj.object_id == forged_base.entry_object:
                bad_witness = tuple(
                    (k, 0.50 if k == "restoration_fidelity" else v)
                    for k, v in (obj.witness or ())
                )
                bad_objs.append(dataclasses.replace(obj, witness=bad_witness))
            else:
                bad_objs.append(obj)
        forged_mech = dataclasses.replace(
            forged_base,
            mechanism_id="forged_cw02_out_of_bounds_trap",
            objects=tuple(bad_objs),
        )
        # Run on a fresh scratch pipeline so we never pollute the main custody chain
        scratch_gate = FormalGenGateV41()
        forged_res = scratch_gate.certify_mechanism_record(forged_mech, source_label="forged_witness")
        results.append({
            "trap": "forged_cw02_out_of_bounds_trap",
            "rejected": not bool(forged_res["accepted"]),
            "detail": str(forged_res["issues"][0]) if forged_res["issues"] else forged_res["lean_status"],
        })

        all_rejected = all(r["rejected"] for r in results)
        return {"all_rejected": all_rejected, "n_traps": len(results), "results": results}
