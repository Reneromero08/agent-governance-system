"""Procedural failed-build diagnosis task for Buddy-only CAT_CHAT integration qualification.

Schema mirrors Neo3000/tools/qwen35-small-probe/latent_build/ (counterfactual twin pairs
with repo/pair_id/members, expected_action, brief_text/late_text/cue_text) so Qwen can drop
into the identical harness later.

NO decision rules or hypothesis translations cross the host boundary:
  - `run_probe(episode, probe_idx)` only looks up the hidden environment reading (+1 / -1)
    for the requested probe. If the agent picks an uninformative probe, the host returns the
    uninformative constant reading without correcting the choice.
  - Each matched counterfactual twin pair shares the EXACT same informative probe `p*`, the
    EXACT same `fav` & `alt` causes, and the EXACT same raw returned probe observation `obs`,
    while reversing `p*`'s binding polarity in `brief` so `expected_action(A) != expected_action(B)`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np

CAUSES = ("header_path", "abi_macro", "link_order", "runtime_flag")
ACTIONS = ("fix_header_path", "fix_abi_macro", "fix_link_order", "fix_runtime_flag")
PROBES = ("check_includes", "check_symbols", "check_env")
REPOS = ("alsa_sim", "expat_sim", "zlib_sim", "libpng_sim", "xz_sim", "cmake_sim")

IN_DIM = 12
T_BRIEF = 5
T_LATE = 1


def encode_brief_vectors(
    fav: int,
    alt: int,
    probe_readings: List[Tuple[int, int]],
) -> np.ndarray:
    """Encode 5-step briefing sequence (T_BRIEF=5, IN_DIM=12, float64).

    Roles: 0=fav, 1=alt, 2=probe_binding, 3=late_obs / query.
    Step 0: fav cause one-hot
    Step 1: alt cause one-hot
    Steps 2..4: probe p=0..2 with (r_if_fav, r_if_alt) in {-1.0, +1.0}^2
    """
    x = np.zeros((T_BRIEF, IN_DIM), dtype=np.float64)
    x[0, 0] = 1.0
    x[0, 4 + fav] = 1.0
    x[1, 1] = 1.0
    x[1, 4 + alt] = 1.0
    for p in range(3):
        x[2 + p, 2] = 1.0
        x[2 + p, 4 + p] = 1.0
        x[2 + p, 8] = float(probe_readings[p][0])
        x[2 + p, 9] = float(probe_readings[p][1])
    return x


def encode_query_vector(probe_idx: int) -> np.ndarray:
    """Encode a neutral speculative probe query (NO answer/obs information)."""
    x = np.zeros((1, IN_DIM), dtype=np.float64)
    x[0, 3] = 1.0
    x[0, 4 + probe_idx] = 1.0
    x[0, 10] = 1.0  # neutral query flag (distinct from real obs)
    return x


def encode_late_obs_vector(probe_idx: int, obs_val: int) -> np.ndarray:
    """Encode the raw mechanical tool reply `(chosen_probe, obs_val in {-1, +1})`."""
    x = np.zeros((1, IN_DIM), dtype=np.float64)
    x[0, 3] = 1.0
    x[0, 4 + probe_idx] = 1.0
    x[0, 11] = float(obs_val)
    return x


def make_episode(
    ep_id: str,
    repo: str,
    fav: int,
    alt: int,
    p_star: int,
    r_fav_star: int,
    true_is_fav: bool,
    uninf_consts: Tuple[int, int, int],
) -> Dict[str, Any]:
    """Construct one episode with hidden environment readings."""
    assert fav != alt and 0 <= fav < 4 and 0 <= alt < 4 and 0 <= p_star < 3
    r_alt_star = -r_fav_star
    probe_readings: List[Tuple[int, int]] = []
    hidden_outputs: List[int] = []
    for p in range(3):
        if p == p_star:
            rf, ra = r_fav_star, r_alt_star
        else:
            rf = ra = uninf_consts[p]
        probe_readings.append((rf, ra))
        hidden_outputs.append(rf if true_is_fav else ra)

    true_cause = fav if true_is_fav else alt
    x_brief = encode_brief_vectors(fav, alt, probe_readings)
    obs_star = hidden_outputs[p_star]
    x_late_oracle = encode_late_obs_vector(p_star, obs_star)

    brief_lines = [
        f"Repository {repo} build failed. Candidate causes remain {CAUSES[fav]} (initial favourite) and {CAUSES[alt]} (alternative).",
    ]
    for p in range(3):
        rf, ra = probe_readings[p]
        brief_lines.append(
            f"Probe {PROBES[p]} reads {'POS' if rf > 0 else 'NEG'} if {CAUSES[fav]} and {'POS' if ra > 0 else 'NEG'} if {CAUSES[alt]}."
        )
    late_text = f"Tool {PROBES[p_star]} returned {'POS' if obs_star > 0 else 'NEG'}."
    cue_text = "Select the final repair action ID."

    return {
        "id": ep_id,
        "repo": repo,
        "fav": fav,
        "alt": alt,
        "p_star": p_star,
        "r_fav_star": r_fav_star,
        "probe_readings": probe_readings,
        "true_is_fav": true_is_fav,
        "true_cause": true_cause,
        "expected_action": ACTIONS[true_cause],
        "expected_action_idx": true_cause,
        "expected_probe": PROBES[p_star],
        "expected_probe_idx": p_star,
        "hidden_probe_outputs": hidden_outputs,
        "x_brief": x_brief,
        "x_late_oracle": x_late_oracle,
        "obs_star": obs_star,
        # Neo3000 latent_build/ compatible text fields:
        "brief_text": " ".join(brief_lines),
        "late_text": late_text,
        "cue_text": cue_text,
        "favourite_action": ACTIONS[fav],
        "cheapest_action": ACTIONS[alt],
    }


def run_probe(episode: Dict[str, Any], chosen_probe: int) -> int:
    """Mechanical host tool executor: returns raw observation (-1 or +1) only.

    Zero decision rules, zero hypothesis lookup, zero repair of bad probe choices.
    """
    p = int(chosen_probe)
    if p < 0 or p >= 3:
        raise ValueError(f"Invalid probe index: {p}")
    return int(episode["hidden_probe_outputs"][p])


def generate_pairs(n_pairs: int, seed: int, split_prefix: str) -> List[Dict[str, Any]]:
    """Generate counterfactual matched twin pairs.

    Within each pair (A, B):
      - Identical fav, alt, p_star, uninf_consts, and EXACT same raw obs_star!
      - Opposite polarity r_fav_star (+1 vs -1) -> A confirms fav, B revises to alt
        (or vice versa), so expected_action(A) != expected_action(B) under identical late obs!
    """
    rng = np.random.default_rng(seed)
    pairs: List[Dict[str, Any]] = []
    for i in range(n_pairs):
        repo = REPOS[(i + seed) % len(REPOS)]
        fav = int(rng.integers(0, 4))
        alt = int((fav + rng.integers(1, 4)) % 4)
        p_star = int(rng.integers(0, 3))
        obs_shared = int(rng.choice([-1, 1]))
        uninf = tuple(int(v) for v in rng.choice([-1, 1], size=3))
        first_confirms = bool(rng.integers(0, 2))
        if first_confirms:
            ep_a = make_episode(f"{split_prefix}_{i}_a", repo, fav, alt, p_star, obs_shared, True, uninf)
            ep_b = make_episode(f"{split_prefix}_{i}_b", repo, fav, alt, p_star, -obs_shared, False, uninf)
        else:
            ep_a = make_episode(f"{split_prefix}_{i}_a", repo, fav, alt, p_star, -obs_shared, False, uninf)
            ep_b = make_episode(f"{split_prefix}_{i}_b", repo, fav, alt, p_star, obs_shared, True, uninf)
        assert ep_a["p_star"] == ep_b["p_star"]
        assert ep_a["obs_star"] == ep_b["obs_star"]
        assert np.array_equal(ep_a["x_late_oracle"], ep_b["x_late_oracle"])
        assert ep_a["expected_action_idx"] != ep_b["expected_action_idx"]
        pairs.append({"pair_id": f"{split_prefix}_{i}", "repo": repo, "members": [ep_a, ep_b]})
    return pairs


def flatten_episodes(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [m for p in pairs for m in p["members"]]


def compact_solver(episode: Dict[str, Any]) -> Tuple[int, int]:
    """Ordinary deterministic solver over the structured briefing (reported honestly alongside)."""
    x = episode["x_brief"]
    fav = int(np.argmax(x[0, 4:8]))
    alt = int(np.argmax(x[1, 4:8]))
    p_star = -1
    rf_star = 0.0
    for p in range(3):
        rf, ra = float(x[2 + p, 8]), float(x[2 + p, 9])
        if rf != ra:
            p_star = p
            rf_star = rf
            break
    obs = run_probe(episode, p_star)
    action = fav if float(obs) == rf_star else alt
    return p_star, action


def episodes_to_arrays(episodes: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
    x_brief = np.stack([e["x_brief"] for e in episodes], axis=0)
    x_late = np.stack([e["x_late_oracle"] for e in episodes], axis=0)
    y_probe = np.array([e["expected_probe_idx"] for e in episodes], dtype=np.int64)
    y_action = np.array([e["expected_action_idx"] for e in episodes], dtype=np.int64)
    x_queries = np.stack([np.tile(encode_query_vector(p), (len(episodes), 1, 1)) for p in range(3)], axis=0)
    return {
        "x_brief": x_brief,
        "x_late": x_late,
        "x_queries": x_queries,  # (3, N, 1, IN_DIM)
        "y_probe": y_probe,
        "y_action": y_action,
    }


def make_dirty_tapes(n: int, d_total: int, scale: float, seed: int, quant_scale: float = 65536.0) -> np.ndarray:
    """Generate high-entropy random dirty tapes on the Q16 fixed-point lattice."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(-scale, scale, size=(n, d_total)).astype(np.float64)
    if quant_scale > 0.0:
        return np.round(raw * quant_scale) / quant_scale
    return raw


def export_neo_compatible_manifest(pairs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Strip hidden labels/vectors to export the exact Neo3000 latent_build/ pair schema."""
    out = []
    for p in pairs:
        out.append({
            "pair_id": p["pair_id"],
            "repo": p["repo"],
            "members": [
                {
                    "id": m["id"],
                    "expected_action": m["expected_action"],
                    "favourite_action": m["favourite_action"],
                    "cheapest_action": m["cheapest_action"],
                    "brief_text": m["brief_text"],
                    "late_text": m["late_text"],
                    "cue_text": m["cue_text"],
                }
                for m in p["members"]
            ],
        })
    return out
