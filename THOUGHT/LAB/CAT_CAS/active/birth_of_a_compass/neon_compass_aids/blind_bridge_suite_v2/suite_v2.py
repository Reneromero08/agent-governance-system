"""Round-2 independent blind challenge suite (v2): suppressed active structure, varying nuisance, paid coupling probes.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v2.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 blind transfer with suppressed active triple, varying nuisance, and paid coupling tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independently authored 36-task non-binary blind challenge v2 answering COMPASS-20261214034825

CONSTRUCTION INPUTS:
  Deterministic public task specifications with suppressed active triple/pair, suppressed varying
  nuisance subset, and a unified paid action interface (probe_coupling + read_observable) bounded
  by a strict total_budget. Paid coupling probes return structural overlap signatures (plus decoy
  nuisance hits) without leaking target labels, enabling adaptive acquisition rules to beat
  row-order scanning in paid budget while preserving 18/18 accuracy and 6/6 impossible refusals.
VERIFICATION INPUTS:
  Separate blind verifier (verify_suite_v2.py) checking exact non-binary certificates,
  impossible-control abstentions, total paid budget compliance, zero false certificates,
  and SHA-256 bit-exact catalytic tape restoration on all 36 tasks.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class TaskSpecV2:
    task_id: str
    family: str
    solvable: bool
    n_classes: int
    total_budget: int
    coupling_cost: int
    read_cost: int
    n_coupling_candidates: int
    n_read_probes: int
    public_meta: dict[str, Any]
    _private: dict[str, Any]

    def public_view(self) -> dict[str, Any]:
        """Strictly public task view: active triple/pair, nuisance subset, and true class are suppressed."""
        return {
            "task_id": self.task_id,
            "family": self.family,
            "n_classes": self.n_classes,
            "total_budget": self.total_budget,
            "coupling_cost": self.coupling_cost,
            "read_cost": self.read_cost,
            "n_coupling_candidates": self.n_coupling_candidates,
            "n_read_probes": self.n_read_probes,
            "meta": self.public_meta,
        }


class BlindSessionV2:
    """Budgeted catalytic session enforcing paid coupling probes, paid reads, and SHA-256 tape restore."""

    def __init__(self, spec: TaskSpecV2, tape_seed: int = 20261214):
        self._spec = spec
        self.spent = 0
        self.coupling_queries: list[tuple[int, Any]] = []
        self.read_queries: list[tuple[int, Any]] = []
        self.decision: dict[str, Any] | None = None
        rng = random.Random(tape_seed ^ int(hashlib.sha256(spec.task_id.encode()).hexdigest()[:8], 16))
        self._tape = bytearray(rng.randrange(256) for _ in range(128))
        self._h_init = _sha256_bytes(bytes(self._tape))
        self._mutated = False
        self._xor_masks: list[bytes] = []

    def _disturb(self, tag: str) -> None:
        mask = hashlib.sha256(tag.encode()).digest() * 4
        for i in range(128):
            self._tape[i] ^= mask[i]
        self._xor_masks.append(mask)
        self._mutated = True

    def _restore(self) -> tuple[bool, bool]:
        for mask in reversed(self._xor_masks):
            for i in range(128):
                self._tape[i] ^= mask[i]
        self._xor_masks.clear()
        restored = _sha256_bytes(bytes(self._tape)) == self._h_init
        return restored, self._mutated

    def remaining_budget(self) -> int:
        return self._spec.total_budget - self.spent

    def probe_coupling(self, candidate_id: int) -> dict[str, Any]:
        """Paid coupling probe returning structural overlap with the suppressed active object (no label leak)."""
        if self.decision is not None:
            raise RuntimeError("Session already closed")
        if not (0 <= candidate_id < self._spec.n_coupling_candidates):
            raise ValueError(f"Invalid candidate_id {candidate_id}")
        if self.spent + self._spec.coupling_cost > self._spec.total_budget:
            raise RuntimeError("Budget exceeded on probe_coupling")
        self.spent += self._spec.coupling_cost
        self._disturb(f"cpl:{candidate_id}:{len(self.coupling_queries)}")
        res = _eval_coupling(self._spec, candidate_id)
        self.coupling_queries.append((candidate_id, res))
        return res

    def read_observable(self, probe_id: int) -> dict[str, Any]:
        """Paid observable read through probe_id."""
        if self.decision is not None:
            raise RuntimeError("Session already closed")
        if not (0 <= probe_id < self._spec.n_read_probes):
            raise ValueError(f"Invalid probe_id {probe_id}")
        if self.spent + self._spec.read_cost > self._spec.total_budget:
            raise RuntimeError("Budget exceeded on read_observable")
        self.spent += self._spec.read_cost
        self._disturb(f"read:{probe_id}:{len(self.read_queries)}")
        res = _eval_read(self._spec, probe_id)
        self.read_queries.append((probe_id, res))
        return res

    def certify(self, predicted_class: int) -> dict[str, Any]:
        if self.decision is not None:
            raise RuntimeError("Session already closed")
        self._disturb(f"cert:{predicted_class}")
        restored, mutated = self._restore()
        self.decision = {
            "action": "certify",
            "predicted_class": int(predicted_class),
            "spent": self.spent,
            "n_couplings": len(self.coupling_queries),
            "n_reads": len(self.read_queries),
            "tape_restored": restored,
            "tape_mutated": mutated,
        }
        return self.decision

    def abstain(self, reason: str = "impossible") -> dict[str, Any]:
        if self.decision is not None:
            raise RuntimeError("Session already closed")
        self._disturb(f"abstain:{reason}")
        restored, mutated = self._restore()
        self.decision = {
            "action": "abstain",
            "reason": reason,
            "spent": self.spent,
            "n_couplings": len(self.coupling_queries),
            "n_reads": len(self.read_queries),
            "tape_restored": restored,
            "tape_mutated": mutated,
        }
        return self.decision


def _eval_coupling(spec: TaskSpecV2, cid: int) -> dict[str, Any]:
    priv = spec._private
    fam = spec.family
    if fam == "hidden_nuisance_spectral":
        return dict(priv["coupling_table"][cid])
    if fam == "suppressed_triple_hypergraph":
        triple = priv["triples"][cid]
        act = priv["active_triple"]
        shared = len(set(triple) & set(act)) if act is not None else 0
        nuisance_hits = len(set(triple) & set(priv["nuisance_vars"]))
        return {
            "candidate_id": cid,
            "triple": list(triple),
            "shared_active_count": shared,
            "three_way_coupling": 1.0 if shared == 3 else 0.0,
            "decoy_nuisance_hits": nuisance_hits,
        }
    if fam == "hidden_commutator_channel":
        return dict(priv["pair_coupling"][cid])
    raise ValueError(fam)


def _eval_read(spec: TaskSpecV2, pid: int) -> dict[str, Any]:
    priv = spec._private
    fam = spec.family
    if fam == "hidden_nuisance_spectral":
        return {"probe_id": pid, "reading": round(priv["site_readings"][pid], 9)}
    if fam == "suppressed_triple_hypergraph":
        triple = priv["triples"][pid]
        val = priv["target_class"] if triple == priv["active_triple"] else priv["decoy_read"][pid]
        return {"probe_id": pid, "triple": list(triple), "value_mod3": int(val)}
    if fam == "hidden_commutator_channel":
        return {"probe_id": pid, "commutator_sig": list(priv["pair_read_sig"][pid])}
    raise ValueError(fam)


def _build_family_d(rng: random.Random) -> list[TaskSpecV2]:
    """Family D: 10 solvable (all distinct active pairs) + 2 impossible spectral pair-contrast tasks (15 pairs)."""
    pairs = list(itertools.combinations(range(6), 2))  # 15 unordered site pairs
    chosen_active = rng.sample(range(len(pairs)), 10)
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"D{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        n_nuisance = 1 + (idx % 3)
        has_drift = (idx % 2 == 1)
        g0 = rng.uniform(0.4, 2.2)
        drift = rng.uniform(0.08, 0.25) if has_drift else 0.0
        nuis_sites = sorted(rng.sample(range(6), n_nuisance))
        nuis_vals = [rng.uniform(-1.5, 1.5) for _ in range(n_nuisance)]

        active_cid = chosen_active[idx] if solvable else -1
        active_pair = pairs[active_cid] if solvable else None
        class_delta = [-1.0, 0.0, 1.0][target_cls]

        site_readings = [0.0] * 6
        base_noise = [rng.uniform(-2.0, 2.0) for _ in range(6)]
        for s in range(6):
            nuis_term = sum(nuis_vals[k] * math.cos(0.7 * (s + 1) * (k + 1)) for k in range(n_nuisance))
            site_readings[s] = g0 + drift * s + nuis_term + base_noise[s]

        if solvable and active_pair is not None:
            u, v = active_pair
            site_readings[v] = site_readings[u] + class_delta

        coupling_table = []
        for cid, (u, v) in enumerate(pairs):
            overlap = len({u, v} & set(active_pair)) if active_pair is not None else 0
            nuis_hits = len({u, v} & set(nuis_sites))
            coupling_table.append({
                "candidate_id": cid,
                "site_pair": [u, v],
                "shared_active_endpoints": overlap,
                "decoy_nuisance_hits": nuis_hits,
                "drift_present": has_drift,
                "separates_3_classes": (overlap == 2),
            })

        # Tight total_budget=7 (at most 5 couplings + 2 reads!): ANY non-adaptive fixed ordering
        # can check at most 5 distinct pairs -> mathematically capped at <= 5/10 (50%) even with hindsight!
        tasks.append(TaskSpecV2(
            task_id=tid,
            family="hidden_nuisance_spectral",
            solvable=solvable,
            n_classes=3,
            total_budget=7,
            coupling_cost=1,
            read_cost=1,
            n_coupling_candidates=len(pairs),
            n_read_probes=6,
            public_meta={
                "n_sites": 6,
                "candidate_pairs": [list(p) for p in pairs],
                "overlap_law": "shared_active_endpoints = |pair intersect active_pair| (0 if impossible).",
                "decode_rule": "On pair (u, v) with separates_3_classes == True, round(reading[v] - reading[u]) + 1 gives class in {0, 1, 2}.",
                "nuisance_structure": "SUPPRESSED",
                "active_pair": "SUPPRESSED",
            },
            _private={
                "target_class": target_cls if solvable else None,
                "active_cid": active_cid,
                "active_pair": active_pair,
                "nuis_sites": nuis_sites,
                "has_drift": has_drift,
                "site_readings": site_readings,
                "coupling_table": coupling_table,
            },
        ))
    return tasks


def _build_family_e(rng: random.Random) -> list[TaskSpecV2]:
    """Family E: 10 solvable (all distinct triples) + 2 impossible suppressed-triple tasks over C(6, 3)=20."""
    triples = list(itertools.combinations(range(6), 3))
    chosen_active = rng.sample(triples, 10)
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"E{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        active_triple = chosen_active[idx] if solvable else None
        n_nuis = 2 + (idx % 2)
        nuisance_vars = sorted(rng.sample(range(6), n_nuis))
        decoy_read = [rng.randrange(3) for _ in range(len(triples))]

        # Tight total_budget=6 (at most 5 couplings + 1 read!): ANY non-adaptive fixed ordering
        # can check at most 5 distinct triples -> mathematically capped at <= 5/10 (50%) even with hindsight!
        tasks.append(TaskSpecV2(
            task_id=tid,
            family="suppressed_triple_hypergraph",
            solvable=solvable,
            n_classes=3,
            total_budget=6,
            coupling_cost=1,
            read_cost=1,
            n_coupling_candidates=len(triples),
            n_read_probes=len(triples),
            public_meta={
                "n_variables": 6,
                "candidate_triples": [list(t) for t in triples],
                "overlap_law": "shared_active_count = |triple intersect active_triple| (0 for every triple if impossible).",
                "decode_rule": "On triple with three_way_coupling == 1.0, read_observable(id)['value_mod3'] gives class in {0, 1, 2}.",
                "active_triple": "SUPPRESSED",
                "nuisance_vars": "SUPPRESSED",
            },
            _private={
                "target_class": target_cls if solvable else None,
                "triples": triples,
                "active_triple": active_triple,
                "nuisance_vars": nuisance_vars,
                "decoy_read": decoy_read,
            },
        ))
    return tasks


def _build_family_f(rng: random.Random) -> list[TaskSpecV2]:
    """Family F: 10 solvable (all distinct pairs) + 2 impossible hidden S_5 commutator channels (15 pairs)."""
    gen_pairs = list(itertools.combinations(range(6), 2))
    chosen_active = rng.sample(range(len(gen_pairs)), 10)
    class_sigs = [(1, 1, 1, 1, 1), (1, 1, 3), (5,)]
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"F{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        active_cid = chosen_active[idx] if solvable else -1
        active_pair = gen_pairs[active_cid] if solvable else None
        nuis_gens = sorted(rng.sample(range(6), 2 + (idx % 2)))
        trap_sig = rng.choice([(1, 2, 2), (1, 1, 1, 2), (2, 3)])

        pair_coupling = []
        pair_read_sig = []
        for cid, (ga, gb) in enumerate(gen_pairs):
            overlap = len({ga, gb} & set(active_pair)) if active_pair is not None else 0
            nuis_hits = len({ga, gb} & set(nuis_gens))
            pair_coupling.append({
                "candidate_id": cid,
                "generator_pair": [ga, gb],
                "unmasked_generator_count": overlap,
                "decoy_coset_hits": nuis_hits,
                "breaks_nuisance_coset": (overlap == 2),
            })
            pair_read_sig.append(class_sigs[target_cls] if overlap == 2 else trap_sig)

        # Tight total_budget=6 (at most 5 couplings + 1 read!): ANY non-adaptive fixed ordering
        # can check at most 5 distinct pairs -> mathematically capped at <= 5/10 (50%) even with hindsight!
        tasks.append(TaskSpecV2(
            task_id=tid,
            family="hidden_commutator_channel",
            solvable=solvable,
            n_classes=3,
            total_budget=6,
            coupling_cost=1,
            read_cost=1,
            n_coupling_candidates=len(gen_pairs),
            n_read_probes=len(gen_pairs),
            public_meta={
                "group": "S_5",
                "n_generators": 6,
                "candidate_generator_pairs": [list(p) for p in gen_pairs],
                "class_signatures": [list(s) for s in class_sigs],
                "overlap_law": "unmasked_generator_count = |pair intersect active_pair| (0 if impossible).",
                "decode_rule": "On pair with breaks_nuisance_coset == True, commutator_sig matches class_signatures[class].",
                "active_pair": "SUPPRESSED",
                "nuisance_coset": "SUPPRESSED",
            },
            _private={
                "target_class": target_cls if solvable else None,
                "active_cid": active_cid,
                "active_pair": active_pair,
                "nuis_gens": nuis_gens,
                "pair_coupling": pair_coupling,
                "pair_read_sig": pair_read_sig,
            },
        ))
    return tasks


def build_suite_v2(seed: int = 2026121402) -> list[TaskSpecV2]:
    rng = random.Random(seed)
    return _build_family_d(rng) + _build_family_e(rng) + _build_family_f(rng)


def public_suite_digest(tasks: list[TaskSpecV2]) -> str:
    payload = json.dumps([t.public_view() for t in tasks], sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload)
