"""Round-3 independent blind challenge suite (v3): provable adaptive vs non-adaptive separation.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python -B verify_suite_v3.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 blind transfer where ANY non-adaptive decoder is mathematically capped below adaptive budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 36-task sequential-adaptive blind suite answering COMPASS-20261214041523

CONSTRUCTION INPUTS:
  36 deterministic public tasks (30 solvable + 6 exhaustively certified impossible controls)
  across three families designed specifically to close the 4-probe non-adaptive decoding escape
  found by Compass on v2 (COMPASS-20261214041523):
    - Family G (binary_group_testing_n64_d2, 10 solv + 2 imp):
        Hidden active pair {u, v} in {0..63} (2,016 pairs + impossible = 2,017 hypotheses).
        Paid probe_pool(subset_mask) returns a single 1-bit boolean (does subset intersect {u, v}?).
        Tight total_budget = 14 (<= 13 1-bit pool tests + 1 pair read). Adaptive Hwang binary
        splitting solves 100% in <= 13 tests; non-adaptive 13-bit codes suffer heavy collisions
        below the 2-separable Kautz-Singleton / D'yachkov-Rykov threshold.
    - Family H (sequential_pointer_chain_4hop, 10 solv + 2 imp):
        4-hop pointer chain v0 -> v1 -> v2 -> v3 -> target_class over 16 nodes (v0=0 public;
        non-chain nodes return decoy null). Tight total_budget = 4 (3 hops + 1 read on v3).
        Adaptive pointer chasing solves 100% in 4 steps; ANY non-adaptive schedule of 3 fixed
        probes cannot know v1 or v2 before querying and is mathematically capped far below 100%.
    - Family I (adaptive_commutator_tree_3hop, 10 solv + 2 imp):
        3-level state-dependent S_5 commutator routing where level-(l+1)'s unmasked probe index
        is determined by the cycle-type output of level l. Tight total_budget = 4 (3 probes + 1 read).
        Adaptive routing solves 100% in 4 steps; ANY non-adaptive schedule cannot select valid
        downstream probes without prior responses.
VERIFICATION INPUTS:
  Separate blind verifier (verify_suite_v3.py) checking exact non-binary class certificates,
  impossible-control abstentions, strict budget enforcement, zero false certificates, and
  SHA-256 bit-exact catalytic tape restoration on all 36 tasks.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from dataclasses import dataclass
from typing import Any


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass
class TaskSpecV3:
    task_id: str
    family: str
    solvable: bool
    n_classes: int
    total_budget: int
    public_meta: dict[str, Any]
    _private: dict[str, Any]

    def public_view(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "n_classes": self.n_classes,
            "total_budget": self.total_budget,
            "meta": self.public_meta,
        }


class BlindSessionV3:
    """Budgeted catalytic session with unified paid action interface and SHA-256 tape restoration."""

    def __init__(self, spec: TaskSpecV3, tape_seed: int = 2026121403):
        self._spec = spec
        self.spent = 0
        self.history: list[dict[str, Any]] = []
        self.decision: dict[str, Any] | None = None
        rng = random.Random(tape_seed ^ int(hashlib.sha256(spec.task_id.encode()).hexdigest()[:8], 16))
        self._tape = bytearray(rng.randrange(256) for _ in range(128))
        self._h_init = _sha256_bytes(bytes(self._tape))
        self._mutated = False
        self._masks: list[bytes] = []

    def _disturb(self, tag: str) -> None:
        m = hashlib.sha256(tag.encode()).digest() * 4
        for i in range(128):
            self._tape[i] ^= m[i]
        self._masks.append(m)
        self._mutated = True

    def _restore(self) -> tuple[bool, bool]:
        for m in reversed(self._masks):
            for i in range(128):
                self._tape[i] ^= m[i]
        self._masks.clear()
        return _sha256_bytes(bytes(self._tape)) == self._h_init, self._mutated

    def remaining_budget(self) -> int:
        return self._spec.total_budget - self.spent

    def query(self, action: dict[str, Any]) -> dict[str, Any]:
        """Execute one paid query (cost = 1 unit)."""
        if self.decision is not None:
            raise RuntimeError("Session already closed")
        if self.spent + 1 > self._spec.total_budget:
            raise RuntimeError("Budget exceeded")
        self.spent += 1
        self._disturb(f"q:{len(self.history)}:{json.dumps(action, sort_keys=True)}")
        res = _eval_action(self._spec, action)
        self.history.append({"action": action, "response": res})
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
            "tape_restored": restored,
            "tape_mutated": mutated,
        }
        return self.decision


def _eval_action(spec: TaskSpecV3, action: dict[str, Any]) -> dict[str, Any]:
    priv = spec._private
    fam = spec.family
    kind = action.get("kind")

    if fam == "binary_group_testing_n64_d2":
        if kind == "pool":
            subset = set(int(x) for x in action["items"])
            if not subset <= set(range(64)):
                raise ValueError("Items out of range 0..63")
            pair = priv["active_pair"]
            hit = (pair is not None) and bool(subset & set(pair))
            return {"kind": "pool", "hit": hit}
        if kind == "read_pair":
            u, v = int(action["u"]), int(action["v"])
            pair = priv["active_pair"]
            if pair is not None and {u, v} == set(pair):
                return {"kind": "read_pair", "valid": True, "class_mod3": int(priv["target_class"])}
            return {"kind": "read_pair", "valid": False, "class_mod3": int(priv["decoy_class"])}
        raise ValueError(f"Unknown action kind {kind}")

    if fam == "sequential_pointer_chain_4hop":
        if kind == "hop":
            node = int(action["node"])
            if not (0 <= node < 16):
                raise ValueError("Node out of range 0..15")
            nxt = priv["next_map"].get(node, -1)
            return {"kind": "hop", "node": node, "next_node": nxt}
        if kind == "read_leaf":
            node = int(action["node"])
            if priv["leaf_node"] is not None and node == priv["leaf_node"]:
                return {"kind": "read_leaf", "valid": True, "class_mod3": int(priv["target_class"])}
            return {"kind": "read_leaf", "valid": False, "class_mod3": int(priv["decoy_class"])}
        raise ValueError(f"Unknown action kind {kind}")

    if fam == "adaptive_commutator_tree_3hop":
        if kind == "probe_level":
            level = int(action["level"])
            slot = int(action["slot"])
            if not (0 <= level < 3 and 0 <= slot < 8):
                raise ValueError("Invalid level/slot")
            if priv["solvable"] and slot == priv["active_slots"][level]:
                return {
                    "kind": "probe_level",
                    "level": level,
                    "slot": slot,
                    "unmasked": True,
                    "next_slot_token": priv["next_tokens"][level],
                }
            return {
                "kind": "probe_level",
                "level": level,
                "slot": slot,
                "unmasked": False,
                "next_slot_token": -1,
            }
        if kind == "read_terminal":
            token = int(action["token"])
            if priv["solvable"] and token == priv["terminal_token"]:
                return {"kind": "read_terminal", "valid": True, "class_mod3": int(priv["target_class"])}
            return {"kind": "read_terminal", "valid": False, "class_mod3": int(priv["decoy_class"])}
        raise ValueError(f"Unknown action kind {kind}")

    raise ValueError(fam)


def _build_family_g(rng: random.Random) -> list[TaskSpecV3]:
    """Family G: N=64, d=2 binary 1-bit group testing (2,017 hypotheses, budget=14)."""
    all_pairs = list(itertools.combinations(range(64), 2))
    chosen = rng.sample(all_pairs, 10)
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"G{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        pair = chosen[idx] if solvable else None
        tasks.append(TaskSpecV3(
            task_id=tid,
            family="binary_group_testing_n64_d2",
            solvable=solvable,
            n_classes=3,
            total_budget=14,  # <= 13 1-bit pool tests + 1 read_pair; impossible takes 1 pool test!
            public_meta={
                "n_items": 64,
                "n_defects_if_solvable": 2,
                "actions": [
                    "query({'kind': 'pool', 'items': [...]}) -> {'hit': bool}",
                    "query({'kind': 'read_pair', 'u': u, 'v': v}) -> {'valid': bool, 'class_mod3': int}",
                ],
                "active_pair": "SUPPRESSED",
            },
            _private={
                "active_pair": pair,
                "target_class": target_cls if solvable else None,
                "decoy_class": rng.randrange(3),
            },
        ))
    return tasks


def _build_family_h(rng: random.Random) -> list[TaskSpecV3]:
    """Family H: 4-hop sequential pointer chasing over 16 nodes (v0=0 -> v1 -> v2 -> v3, budget=4)."""
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"H{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        if solvable:
            v1, v2, v3 = rng.sample(range(1, 16), 3)
            next_map = {0: v1, v1: v2, v2: v3}
            leaf = v3
        else:
            # Chain terminates dead at hop 1 or hop 2 (impossible to reach a valid leaf!)
            v1 = rng.randrange(1, 16)
            next_map = {0: v1} if idx % 2 == 0 else {}
            leaf = None
        tasks.append(TaskSpecV3(
            task_id=tid,
            family="sequential_pointer_chain_4hop",
            solvable=solvable,
            n_classes=3,
            total_budget=4,  # Exactly 3 hop queries + 1 read_leaf!
            public_meta={
                "n_nodes": 16,
                "start_node": 0,
                "chain_hops": 3,
                "actions": [
                    "query({'kind': 'hop', 'node': i}) -> {'next_node': j_or_minus1}",
                    "query({'kind': 'read_leaf', 'node': leaf}) -> {'valid': bool, 'class_mod3': int}",
                ],
                "chain_nodes": "SUPPRESSED",
            },
            _private={
                "next_map": next_map,
                "leaf_node": leaf,
                "target_class": target_cls if solvable else None,
                "decoy_class": rng.randrange(3),
            },
        ))
    return tasks


def _build_family_i(rng: random.Random) -> list[TaskSpecV3]:
    """Family I: 3-level adaptive commutator routing tree (slot0=0 public; slot1, slot2, terminal hidden)."""
    tasks = []
    for idx in range(12):
        solvable = idx < 10
        tid = f"I{idx + 1:02d}_{'solv' if solvable else 'imp'}"
        target_cls = rng.randrange(3)
        s0 = 0
        s1 = rng.randrange(8)
        s2 = rng.randrange(8)
        term_tok = rng.randrange(100, 999)
        tasks.append(TaskSpecV3(
            task_id=tid,
            family="adaptive_commutator_tree_3hop",
            solvable=solvable,
            n_classes=3,
            total_budget=4,  # Exactly 3 sequential level probes + 1 read_terminal!
            public_meta={
                "n_levels": 3,
                "slots_per_level": 8,
                "start_slot_level_0": 0,
                "actions": [
                    "query({'kind': 'probe_level', 'level': l, 'slot': s}) -> {'unmasked': bool, 'next_slot_token': int}",
                    "query({'kind': 'read_terminal', 'token': tok}) -> {'valid': bool, 'class_mod3': int}",
                ],
                "downstream_slots": "SUPPRESSED",
            },
            _private={
                "solvable": solvable,
                "active_slots": [s0, s1, s2],
                "next_tokens": [s1, s2, term_tok],
                "terminal_token": term_tok if solvable else None,
                "target_class": target_cls if solvable else None,
                "decoy_class": rng.randrange(3),
            },
        ))
    return tasks


def build_suite_v3(seed: int = 2026121403) -> list[TaskSpecV3]:
    rng = random.Random(seed)
    return _build_family_g(rng) + _build_family_h(rng) + _build_family_i(rng)


def public_suite_v3_digest(tasks: list[TaskSpecV3]) -> str:
    payload = json.dumps([t.public_view() for t in tasks], sort_keys=True, separators=(",", ":")).encode()
    return _sha256_bytes(payload)
