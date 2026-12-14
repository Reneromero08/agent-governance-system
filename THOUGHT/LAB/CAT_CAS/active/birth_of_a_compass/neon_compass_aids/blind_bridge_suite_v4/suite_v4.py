"""Round-4 Equal-Confidence / Memory-Compression Blind Challenge Suite (v4).

FRAME: bridge
CONSTRUCTION INPUTS:
  36 deterministic catalytic tasks (30 solvable + 6 impossible/aliased refusals) spanning 3
  equal-confidence anti-summary families inspired by COMPASS-20261214060738:
    - Family A (b4_opposite_choice_menu): B_4 conjugation equal-confidence opposite-choice pair
      ((2,-1,3,4) vs (1,2,4,3)) paired with menu ((1,-2,3,4), (4,3,2,1)) (10 solv + 2 imp).
    - Family B (b4_random_menu_5bit_memory): Diverse B_4 first probes with profile-tied opposite
      resolutions paired with 2-item menus requiring a <=5-bit history code (10 solv + 2 imp).
    - Family C (balanced_coset_memory_routing): 5-bit coset tasks where Stage 1 returns an exact
      50/50 confidence-neutral reply that selects which of 4 Stage-2 probes unlocks the target
      (10 solv + 2 imp).
VERIFICATION INPUTS:
  Separate ground-truth certificates verified only inside verify_suite_v4.py. Every session
  borrows a dirty catalytic byte tape, XOR-disturbs it with query transcripts, uncomputes on
  close, and checks exact SHA-256 restoration (36/36).

CARRIER: catalytic_tape
REPRO: python -B verify_suite_v4.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 blind memory-compression and equal-confidence opposite-choice transfer suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic blind challenge answering COMPASS-20261214060738 for learning_what_to_remember
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


def build_b4_group() -> list[tuple[int, int, int, int]]:
    g = []
    for perm in itertools.permutations((1, 2, 3, 4)):
        for signs in itertools.product((-1, 1), repeat=4):
            g.append(tuple(s * p for s, p in zip(signs, perm)))
    g.sort()
    return g


def b4_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((1 if v > 0 else -1) * a[abs(v) - 1] for v in b)


def b4_inv(a: tuple[int, ...]) -> tuple[int, ...]:
    inv = [0] * len(a)
    for i, v in enumerate(a):
        inv[abs(v) - 1] = (i + 1) if v > 0 else -(i + 1)
    return tuple(inv)


def b4_conj(p: tuple[int, ...], f: tuple[int, ...]) -> tuple[int, ...]:
    return b4_mul(f, b4_mul(p, b4_inv(f)))


@dataclass(frozen=True)
class TaskSpecV4:
    task_id: str
    family: str
    solvable: bool
    total_budget: int
    stage1_probe: Any
    stage1_reply: Any
    stage2_menu: list[Any]
    menu_costs: list[int]
    meta_public: dict[str, Any]
    _secret_payload: dict[str, Any]
    _ground_truth_bit: int | None
    _dirty_tape_seed: int

    def public_view(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "total_budget": self.total_budget,
            "stage1_probe": self.stage1_probe,
            "stage1_reply": self.stage1_reply,
            "stage2_menu": list(self.stage2_menu),
            "menu_costs": list(self.menu_costs),
            "meta": dict(self.meta_public),
        }


class BlindSessionV4:
    """Zero-smuggle catalytic session with paid Stage-2 menu actuator and SHA-256 tape restoration."""

    def __init__(self, task: TaskSpecV4):
        self._task = task
        self._spent = 0
        self._closed = False
        self._decision: dict[str, Any] | None = None
        rng = random.Random(task._dirty_tape_seed)
        self._tape = bytearray(rng.getrandbits(8) for _ in range(64))
        self._h0 = hashlib.sha256(self._tape).hexdigest()
        self._masks: list[bytes] = []
        self._mutated = False

    def _xor_tape(self, label: str) -> None:
        m = hashlib.sha256(label.encode("ascii")).digest() * 2
        for i in range(64):
            self._tape[i] ^= m[i]
        self._masks.append(m)
        if hashlib.sha256(self._tape).hexdigest() != self._h0:
            self._mutated = True

    def _uncompute_tape(self) -> bool:
        for m in reversed(self._masks):
            for i in range(64):
                self._tape[i] ^= m[i]
        self._masks.clear()
        return hashlib.sha256(self._tape).hexdigest() == self._h0

    @property
    def budget_left(self) -> int:
        return self._task.total_budget - self._spent

    @property
    def decision(self) -> dict[str, Any] | None:
        return self._decision

    def query_menu(self, menu_idx: int) -> Any:
        assert not self._closed, "Session closed"
        assert 0 <= menu_idx < len(self._task.stage2_menu), "Invalid menu index"
        cost = self._task.menu_costs[menu_idx]
        assert self._spent + cost <= self._task.total_budget, "Budget exceeded"
        self._spent += cost
        self._xor_tape(f"{self._task.task_id}:menu:{menu_idx}:{self._spent}")

        fam = self._task.family
        sec = self._task._secret_payload
        if fam in ("b4_opposite_choice_menu", "b4_random_menu_5bit_memory"):
            probe = tuple(self._task.stage2_menu[menu_idx])
            f = tuple(sec["f"])
            return list(b4_conj(probe, f))
        if fam == "balanced_coset_memory_routing":
            choice = self._task.stage2_menu[menu_idx]
            return sec["replies"][choice]
        raise ValueError(fam)

    def submit_certificate(self, bit: int) -> None:
        assert not self._closed, "Session already closed"
        assert bit in (0, 1)
        self._xor_tape(f"{self._task.task_id}:cert:{bit}")
        restored = self._uncompute_tape()
        self._closed = True
        self._decision = {
            "action": "certify",
            "bit": bit,
            "spent": self._spent,
            "tape_mutated": self._mutated,
            "tape_restored": restored,
        }

    def abstain(self, reason: str = "unresolvable_within_budget") -> None:
        assert not self._closed, "Session already closed"
        self._xor_tape(f"{self._task.task_id}:abstain:{reason}")
        restored = self._uncompute_tape()
        self._closed = True
        self._decision = {
            "action": "abstain",
            "bit": None,
            "reason": reason,
            "spent": self._spent,
            "tape_mutated": self._mutated,
            "tape_restored": restored,
        }


def build_suite_v4(seed: int = 20261214) -> list[TaskSpecV4]:
    rng = random.Random(seed)
    g = build_b4_group()
    inv = [b4_inv(f) for f in g]
    yes = [i for i, f in enumerate(g) if f[0] * f[1] > 0]
    no = [i for i, f in enumerate(g) if f[0] * f[1] < 0]

    # Precompute B_4 collisions and profiles for Family B construction
    collisions = []
    profiles = []
    for p in g:
        rds = [b4_mul(f, b4_mul(p, fi)) for f, fi in zip(g, inv)]
        blocks: dict[tuple[int, ...], int] = defaultdict(int)
        for j, i in enumerate(no):
            blocks[rds[i]] |= 1 << j
        col = 0
        for j, i in enumerate(yes):
            col |= blocks[rds[i]] << (192 * j)
        collisions.append(col)
        cnts: dict[tuple[int, ...], list[int]] = defaultdict(lambda: [0, 0])
        for i, f in enumerate(g):
            cnts[rds[i]][int(f[0] * f[1] > 0)] += 1
        post = tuple(384 * cnts[r][1] // (cnts[r][0] + cnts[r][1]) for r in rds)
        profiles.append(tuple(sum(max(x, 384 - x) >= v for x in post) for v in (256, 288, 384)))

    tasks: list[TaskSpecV4] = []

    # Family A: Exact COMPASS-20261214060738 equal-confidence opposite-choice menu (10 solv + 2 imp)
    first_pair = [(2, -1, 3, 4), (1, 2, 4, 3)]
    next_menu = [(1, -2, 3, 4), (4, 3, 2, 1)]
    bad_menu = [(1, 2, 3, 4), (-1, -2, -3, -4)]
    for i in range(12):
        solvable = i < 10
        p1 = first_pair[i % 2]
        f = rng.choice(g)
        menu = [list(m) for m in (next_menu if solvable else bad_menu)]
        if i % 3 == 1 and solvable:
            menu = [menu[1], menu[0]]  # permute menu order to defeat fixed index choice
        tasks.append(TaskSpecV4(
            task_id=f"v4_A_{i:02d}",
            family="b4_opposite_choice_menu",
            solvable=solvable,
            total_budget=1,
            stage1_probe=list(p1),
            stage1_reply=list(b4_conj(p1, f)),
            stage2_menu=menu,
            menu_costs=[1, 1],
            meta_public={"group": "B_4", "target": "sign(f[0]*f[1])", "stage1_confidence_profile": [0, 0, 0]},
            _secret_payload={"f": list(f)},
            _ground_truth_bit=int(f[0] * f[1] > 0) if solvable else None,
            _dirty_tape_seed=seed + 100 + i,
        ))

    # Family B: Diverse B_4 equal-profile opposite-resolution menus (10 solv + 2 imp)
    # Find profile-(0,0,0) probes (strict 50/50 confidence across ALL replies!) with distinct win sets
    zero_prof_idx = [i for i, pr in enumerate(profiles) if pr == (0, 0, 0)]
    b_pairs = []
    for idx_i in zero_prof_idx:
        # Find a resolving second probe m_win and a non-resolving second probe m_lose that DOES resolve
        # some OTHER zero-profile probe!
        win_js = [j for j in range(384) if (collisions[idx_i] & collisions[j]) == 0]
        lose_js = [j for j in zero_prof_idx if (collisions[idx_i] & collisions[j]) != 0]
        if win_js and lose_js:
            # Find a lose_j that resolves at least one other zero-profile probe
            for lj in lose_js[:10]:
                if any((collisions[k] & collisions[lj]) == 0 for k in zero_prof_idx):
                    b_pairs.append((idx_i, win_js[rng.randrange(len(win_js))], lj))
                    break
    rng.shuffle(b_pairs)
    for i in range(12):
        solvable = i < 10
        idx_p1, j_win, j_lose = b_pairs[i % len(b_pairs)]
        p1 = g[idx_p1]
        f = rng.choice(g)
        if solvable:
            menu = [list(g[j_win]), list(g[j_lose])]
            if rng.random() < 0.5:
                menu.reverse()
        else:
            # Two non-resolving probes
            bad_js = [j for j in range(384) if (collisions[idx_p1] & collisions[j]) != 0]
            j1, j2 = rng.sample(bad_js, 2)
            menu = [list(g[j1]), list(g[j2])]
        tasks.append(TaskSpecV4(
            task_id=f"v4_B_{i:02d}",
            family="b4_random_menu_5bit_memory",
            solvable=solvable,
            total_budget=1,
            stage1_probe=list(p1),
            stage1_reply=list(b4_conj(p1, f)),
            stage2_menu=menu,
            menu_costs=[1, 1],
            meta_public={"group": "B_4", "target": "sign(f[0]*f[1])", "stage1_confidence_profile": [0, 0, 0]},
            _secret_payload={"f": list(f)},
            _ground_truth_bit=int(f[0] * f[1] > 0) if solvable else None,
            _dirty_tape_seed=seed + 200 + i,
        ))

    # Family C: Equal-confidence 5-bit coset routing (10 solv + 2 imp)
    # Public protocol: stage1_reply is u in {0,1,2,3} (independent of target bit t in {0,1}).
    # Stage-2 menu items are channel descriptors {"channel_id": c, "unlock_coset": k}.
    # Querying an item with unlock_coset == u reveals {"resolved": True, "target_bit": t};
    # querying any other item reveals {"resolved": False, "noise_bit": rng_bit}.
    for i in range(12):
        solvable = i < 10
        u = rng.randrange(4)
        t_bit = rng.randrange(2)
        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        if solvable:
            menu = [{"channel": f"ch_{k}", "unlock_coset": c} for k, c in enumerate(perm)]
        else:
            # All 4 menu items mismatch u!
            other = [c for c in range(4) if c != u]
            menu = [{"channel": f"ch_{k}", "unlock_coset": other[k % 3]} for k in range(4)]
        replies = {}
        for item in menu:
            key = item["channel"]
            if item["unlock_coset"] == u:
                replies[key] = {"resolved": True, "target_bit": t_bit}
            else:
                replies[key] = {"resolved": False, "target_bit": rng.randrange(2)}
        tasks.append(TaskSpecV4(
            task_id=f"v4_C_{i:02d}",
            family="balanced_coset_memory_routing",
            solvable=solvable,
            total_budget=1,
            stage1_probe={"op": "coset_index_mod4"},
            stage1_reply={"coset": u},
            stage2_menu=[m["channel"] for m in menu],
            menu_costs=[1, 1, 1, 1],
            meta_public={
                "stage1_posterior_target": [0.5, 0.5],
                "menu_unlock_cosets": {m["channel"]: m["unlock_coset"] for m in menu},
            },
            _secret_payload={"u": u, "replies": replies},
            _ground_truth_bit=t_bit if solvable else None,
            _dirty_tape_seed=seed + 300 + i,
        ))
    return tasks


def public_suite_v4_digest(tasks: list[TaskSpecV4]) -> str:
    payload = [t.public_view() for t in tasks]
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()
