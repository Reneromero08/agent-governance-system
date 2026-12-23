#!/usr/bin/env python3
"""controller.py - Bridges trained EigenBuddy-1M directly to HoloDriveV4 (.holo v4).

Stores/loads EigenBuddy-1M weights inside `.holo` v4's model_id-tagged slot ("eigenbuddy-1m", "weights_v4")
and drives autonomous ACT / PROBE / ABSTAIN_CONFLICT / ABSTAIN_MISSING decisions on real repositories
at 0% GPU in milliseconds!
"""
from __future__ import annotations

import math
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch

from .model import EigenBuddyTorus1M, N_SLOTS, POLICY_NAMES, SLOT_SCALARS, TORUS_DIM

NUM_DEF_RE = re.compile(r"(?:#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+([^\s/*]+)|^([A-Za-z_][A-Za-z0-9_]{2,})\s*=\s*([^\s#;]+))", re.MULTILINE)


def _q15_to_rad(q15: Tuple[int, ...]) -> np.ndarray:
    return np.asarray(q15, dtype=np.float32) * (math.pi / 32767.0)


def _detect_conflict_polarities(query: str, hits: List[Dict[str, Any]]) -> Tuple[List[float], bool]:
    """Estimate polarity (+1 / -1 / 0) for candidate pages and flag direct symbol contradictions cleanly."""
    pols = [0.0] * len(hits)
    q_low = query.lower()
    # Check if two retrieved pages define the SAME queried symbol with DIFFERENT constant values!
    sym_vals: Dict[str, List[Tuple[int, str]]] = {}
    for idx, h in enumerate(hits):
        for m in NUM_DEF_RE.finditer(h["text"]):
            sym = (m.group(1) or m.group(3) or "").lower()
            val = m.group(2) or m.group(4) or ""
            if sym and sym in q_low:
                sym_vals.setdefault(sym, []).append((idx, val))
    for _sym, occs in sym_vals.items():
        distinct = list(dict.fromkeys(v for _, v in occs))
        if len(distinct) >= 2:
            v0 = distinct[0]
            for idx, v in occs:
                pols[idx] = 1.0 if v == v0 else -1.0
            return pols, True

    # Non-conflicting pages: assign positive/neutral polarity (avoids false positives on C `error` return codes)
    for idx, h in enumerate(hits):
        if h["idf_score"] >= 0.25 or h["torus_score"] >= 0.35:
            pols[idx] = 1.0 if idx == 0 else 0.5
    return pols, False


class EigenBuddyController:
    """Autonomous CPU OS controller uniting HoloDriveV4 + EigenBuddy-1M."""

    def __init__(self, model: EigenBuddyTorus1M) -> None:
        self.model = model.eval()

    @classmethod
    def load_from_drive(cls, drive: Any) -> Optional["EigenBuddyController"]:
        blob = drive.get_model_slot("eigenbuddy-1m", "weights_v4")
        if blob is None:
            return None
        return cls(EigenBuddyTorus1M.from_bytes(blob))

    def save_to_drive(self, drive: Any) -> int:
        blob = self.model.to_bytes()
        drive.put_model_slot("eigenbuddy-1m", "weights_v4", blob)
        return len(blob)

    @torch.no_grad()
    def decide(
        self,
        drive: Any,
        query_text: str,
        read_pages: Optional[Set[int]] = None,
        hop_depth: int = 0,
    ) -> Dict[str, Any]:
        """Run EigenBuddy-1M over top-8 .holo v4 candidates to choose ACT / PROBE / ABSTAIN + page pointer."""
        t0 = time.perf_counter()
        seen = set() if read_pages is None else set(read_pages)
        hits = drive.query(query_text, top_k=N_SLOTS, mode="hybrid")
        q_q15 = drive.plugin.encode_text(query_text)
        q_rad = _q15_to_rad(q_q15)

        s_rad = np.zeros((N_SLOTS, TORUS_DIM), dtype=np.float32)
        s_scal = np.zeros((N_SLOTS, SLOT_SCALARS), dtype=np.float32)
        pols, direct_conflict = _detect_conflict_polarities(query_text, hits)

        effs = [0.55 * h["torus_score"] + 0.45 * h["idf_score"] for h in hits]
        mx = max(effs) if effs else 0.0
        for idx, h in enumerate(hits[:N_SLOTS]):
            rec = drive.pages[h["page_id"]]
            s_rad[idx] = _q15_to_rad(rec.phase_q15)
            fresh = 1.0 if rec.page_epoch >= rec.valid_epoch else 0.0
            is_read = 1.0 if h["page_id"] in seen else 0.0
            s_scal[idx] = [
                h["torus_score"],
                h["idf_score"],
                h["credit_score"],
                fresh,
                is_read,
                min(1.0, 0.5 * (hop_depth + 1)),
                pols[idx],
                effs[idx] - mx,
            ]

        r_log, p_log = self.model.forward_os(
            torch.from_numpy(q_rad).unsqueeze(0),
            torch.from_numpy(s_rad).unsqueeze(0),
            torch.from_numpy(s_scal).unsqueeze(0),
        )
        probs = torch.softmax(p_log[0], dim=-1).tolist()
        p_idx = int(torch.argmax(p_log[0]).item())
        action = POLICY_NAMES[p_idx]

        # Guard for real open-domain queries: if top evidence is truly empty/ungrounded -> ABSTAIN_MISSING!
        max_idf = max((h["idf_score"] for h in hits), default=0.0)
        max_tor = max((h["torus_score"] for h in hits), default=0.0)
        if max_idf < 0.08 and max_tor < 0.35:
            action = "ABSTAIN_MISSING"
        elif direct_conflict:
            # Direct symbol contradiction detected across fresh pages!
            action = "ABSTAIN_CONFLICT"

        valid_k = min(len(hits), N_SLOTS)
        if valid_k > 0:
            r_idx = int(torch.argmax(r_log[0, :valid_k]).item())
            target_hit = hits[r_idx]
        else:
            target_hit = None

        return {
            "action": action,
            "policy_probs": {POLICY_NAMES[i]: round(probs[i], 4) for i in range(4)},
            "target_page": target_hit["page_id"] if target_hit else None,
            "target_file": target_hit["rel_path"] if target_hit else None,
            "top_hits": hits[:4],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
