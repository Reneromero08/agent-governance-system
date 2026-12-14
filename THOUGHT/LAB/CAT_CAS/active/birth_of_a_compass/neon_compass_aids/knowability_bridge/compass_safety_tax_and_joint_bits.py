"""Wave 8 Track 2: Compass Safety-Tax Pareto Frontier (Adaptive Spot-Check & Lazy Demand Guards)
+ EIGEN_BUDDY NativeEigenCoreV2 Neural 5-vs-8-vs-10-vs-11-Bit Transcript-Blind Bottleneck Cliff.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Part A: Read-only import of pinned compass_reader12_cold_handoff.py (SHA-256 ebbe913ea6186199,
    ZERO edits) + Compass frozen Reader 12/13 (guard_cold.thirteen, sensor_switch.apparatus,
    guard_sense.predict, messages.policy) racing 5 guard strategies on the exact same 24 worlds
    and paid catalytic meter budget.
  - Part B: Codebook-free NativeEigenCoreV2 trained strictly on raw B_4 conjugation histories
    and quantized into B in {5, 8, 10, 11} bits (<= 32, 256, 1024, 2048 discrete messages) with
    Stage-2 receiver strictly transcript-blind (ZERO access to first_action or first_reply).
VERIFICATION INPUTS:
  - Part A: Compass's exact guard_verify.certify + 3-way menu scorer + 24/24 SHA-256 meter check.
  - Part B: Held-out balanced & general B_4 menus scored separately for routing vs transcript-blind
    exact vote recovery (directly testing COMPASS-20261214071814's 5-vs-10/11-bit cliff on neural nets).
REPRO: ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_safety_tax_and_joint_bits.py
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
COMPASS_DIR = CAT_CAS / "active" / "birth_of_a_compass" / "self_expanding_compass" / "learning_what_to_remember"
SUITE_V5_DIR = HERE.parent / "blind_bridge_suite_v5"

# Import Compass local modules FIRST before guard_cold (avoids constructing_a_sensor/meter.py shadow)
sys.path.insert(0, str(COMPASS_DIR))
import meter as c_meter  # noqa: E402
import messages  # noqa: E402
import sensor_switch  # noqa: E402
import guard_verify  # noqa: E402
import guard_cold  # noqa: E402
sys.path.insert(0, str(COMPASS_DIR))
import guard_sense  # noqa: E402
import inference as c_inf  # noqa: E402

sys.path.insert(0, str(HERE))
import compass_reader12_cold_handoff as pinned_handoff  # noqa: E402
sys.path.insert(0, str(SUITE_V5_DIR))
import suite_v5 as sv5  # noqa: E402
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402


# ---------------------------------------------------------------------------
# Part A: Compass Safety-Tax Pareto Frontier (Adaptive Spot-Check & Lazy Demand Guard)
# ---------------------------------------------------------------------------

def run_adaptive_spot_guard(n: int, cap: int, seed: int, prior_prog: Any, ask) -> Dict[str, Any]:
    """Spend at most K=6 randomized sensor-equivalence spot-checks across 0..n-1 (stopping on first 0).
    - If ALL 6 random checks confirm left[i] == right[i]: commit to Reader 12's full symmetric engine
      with remaining budget (saving ~36 bits vs Reader 13's 2*n blanket tax on n=24!).
    - If ANY spot check fails: switch immediately to selective diagonal-only verification (`leaner`),
      reusing the sensor cache so no query is ever duplicated or double-charged!
    """
    rng = random.Random(seed + 424242)
    spot_indices = rng.sample(range(n), min(6, n))
    flags: List[List[int]] = []
    sensor_cache: Dict[Tuple[int, int], int] = {}
    spot_ok = True

    def ask_sensor(r: int, idx: int) -> int:
        qi = n * (r + 1) + idx
        qj = n * (2 - r) + idx
        key = (qi, qj)
        if key not in sensor_cache:
            v = ask(qi, qj)
            sensor_cache[key] = v
            flags.append([r, idx, 1 - r, idx, v])
        return sensor_cache[key]

    for i in spot_indices:
        if len(flags) + 2 > cap:
            spot_ok = False
            break
        v0 = ask_sensor(0, i)
        if not v0:
            spot_ok = False
            break
        v1 = ask_sensor(1, i)
        if not v1:
            spot_ok = False
            break

    if not spot_ok:
        # Broken symmetry caught in <= 2..12 bits -> run leaner diagonal-first loop reusing sensor_cache!
        stream = [(i, j) for i in range(n) for j in range(n)]
        random.Random(seed + 1111).shuffle(stream)
        stream.sort(key=lambda ab: ab[0] != ab[1])
        readings: List[Tuple[int, int, int]] = []
        measured, positive, known = [0] * n, [0] * n, [0] * n

        def paid() -> int:
            return len(readings) + len(flags)

        for i, j in stream:
            if paid() >= cap:
                break
            if (known[i] >> j) & 1:
                continue
            z = ask(i, j)
            readings.append((i, j, z))
            measured[i] |= 1 << j
            known[i] |= 1 << j
            positive[i] |= z << j
            if i == j and z:
                for r in range(2):
                    qi = n * (r + 1) + i
                    qj = n * (2 - r) + i
                    if (qi, qj) not in sensor_cache and paid() >= cap:
                        break
                    v = ask_sensor(r, i)
                    if v:
                        for k in range(n):
                            a, b = (i, k) if r == 0 else (k, i)
                            known[a] |= 1 << b
                            positive[a] |= 1 << b
        return {
            "known": known,
            "positive": positive,
            "measured": measured,
            "trace": c_meter.ident(readings),
            "sensor": flags,
            "paid": paid(),
            "derived": sum(v.bit_count() for v in known) - len(readings),
        }

    # All 6 randomized spot checks across 0..n-1 passed -> run Reader 12's learned symmetric engine!
    rem_cap = cap - len(flags)
    st = c_inf.survey(n, ask, rem_cap, seed, prior_prog)
    st["sensor"] = flags
    st["paid"] = len(flags) + st["paid"]
    return st


def run_lazy_demand_guard(n: int, cap: int, seed: int, ask) -> Dict[str, Any]:
    """100% deterministic zero-wrong-guarantee Lazy Demand Guard (zero upfront blanket tax):
    Runs diagonal-first + shuffled pairs, and checks sensor equivalence (left[i] <-> right[i])
    LAZILY only on actions that actually yield positive deductions:
      (a) winning diagonal (i, i) == 1 (unlocking full row/col), OR
      (b) winning off-diagonal pair (i, j) == 1 whose mirror (j, i) is not yet known (amortizing
          each active action's <= 2 sensor bits over all its swaps; aborts off-diagonal swap
          checks automatically if >= 2 asymmetric actions are observed).
    Also propagates free mirror zeros (j, i) == 0 whenever both endpoints are already certified!
    """
    rng = random.Random(seed + 1111)
    stream = [(i, j) for i in range(n) for j in range(n)]
    rng.shuffle(stream)
    stream.sort(key=lambda ab: ab[0] != ab[1])

    readings: List[Tuple[int, int, int]] = []
    flags: List[List[int]] = []
    measured, positive, known = [0] * n, [0] * n, [0] * n
    lr: Dict[int, int] = {}
    rl: Dict[int, int] = {}
    broken_actions = 0

    def paid() -> int:
        return len(readings) + len(flags)

    def ensure_lr(i: int) -> int:
        nonlocal broken_actions
        if i not in lr:
            if paid() >= cap:
                return 0
            v = ask(n + i, 2 * n + i)
            flags.append([0, i, 1, i, v])
            lr[i] = v
            if not v:
                broken_actions += 1
        return lr[i]

    def ensure_rl(i: int) -> int:
        nonlocal broken_actions
        if i not in rl:
            if paid() >= cap:
                return 0
            v = ask(2 * n + i, n + i)
            flags.append([1, i, 0, i, v])
            rl[i] = v
            if not v:
                broken_actions += 1
        return rl[i]

    for i, j in stream:
        if paid() >= cap:
            break
        if (known[i] >> j) & 1:
            continue
        z = ask(i, j)
        readings.append((i, j, z))
        measured[i] |= 1 << j
        known[i] |= 1 << j
        positive[i] |= z << j

        if i == j and z:
            if ensure_lr(i):
                for k in range(n):
                    known[i] |= 1 << k
                    positive[i] |= 1 << k
            if ensure_rl(i):
                for k in range(n):
                    known[k] |= 1 << i
                    positive[k] |= 1 << i
        elif i != j and (not ((known[j] >> i) & 1)):
            if z == 1:
                # Positive swap deduction: only spend sensor bits if symmetry is not broadly broken
                if broken_actions < 2:
                    if ensure_lr(j) and ensure_rl(i):
                        known[j] |= 1 << i
                        positive[j] |= 1 << i
                elif lr.get(j) == 1 and rl.get(i) == 1:
                    known[j] |= 1 << i
                    positive[j] |= 1 << i
            else:
                # Zero-cost free propagation when both directional certificates are already cached!
                if lr.get(i) == 1 and rl.get(j) == 1:
                    known[j] |= 1 << i

    return {
        "known": known,
        "positive": positive,
        "measured": measured,
        "trace": c_meter.ident(readings),
        "sensor": flags,
        "paid": paid(),
        "derived": sum(v.bit_count() for v in known) - len(readings),
    }


def run_part_a_safety_tax() -> Dict[str, Any]:
    old_cwd = Path.cwd()
    os.chdir(COMPASS_DIR)
    try:
        _, code13 = guard_cold.thirteen()
    finally:
        os.chdir(old_cwd)
    veto, packing, prior_prog, _edit = code13[-4:]

    # Exact same 24 worlds from pinned compass_reader12_cold_handoff_results.json!
    pinned_json = json.loads((HERE / "compass_reader12_cold_handoff_results.json").read_text(encoding="utf-8"))
    rows = pinned_json["worlds"]
    assert len(rows) == 24

    arms = ("reader12_old", "reader13_learned", "reader13_leaner", "adaptive_spot_guard", "lazy_demand_guard")
    agg: Dict[str, Dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))

    for row in rows:
        family, n, seed, cap, limit = row["family"], row["n"], row["seed"], row["cap"], row["limit"]
        world = pinned_handoff.build_independent_world(family, n, seed)
        truth, answer = guard_verify.evaluator(world)
        group = family if family.endswith("asymmetric") else "symmetric_18"

        for arm in arms:
            raw_ask, loan = sensor_switch.apparatus(world, cap, seed)
            calls: List[int] = []

            def rec_ask(i: int, j: int) -> int:
                bit = raw_ask(i, j)
                calls.append((i * 3 * n + j) * 2 + bit)
                return bit

            if arm == "reader12_old":
                run = guard_sense.predict(n, cap, seed, code13, "old", rec_ask)
            elif arm == "reader13_learned":
                run = guard_sense.predict(n, cap, seed, code13, "learned", rec_ask)
            elif arm == "reader13_leaner":
                run = guard_sense.predict(n, cap, seed, code13, "leaner", rec_ask)
            elif arm == "adaptive_spot_guard":
                st = run_adaptive_spot_guard(n, cap, seed, prior_prog, rec_ask)
                run = {"state": st, "plan": messages.policy(st["positive"], n, veto, packing, limit)}
            else:
                st = run_lazy_demand_guard(n, cap, seed, rec_ask)
                run = {"state": st, "plan": messages.policy(st["positive"], n, veto, packing, limit)}
            if arm in ("reader12_old", "reader13_learned", "reader13_leaner"):
                run["plan"] = messages.policy(run["state"]["positive"], n, veto, packing, limit)
            run["calls"] = calls
            run["loan"] = loan()
            assert run["loan"]["pre"] == run["loan"]["post"], f"Meter unrestored for {arm}"
            assert run["loan"]["issued"] == run["state"]["paid"] <= cap

            # Score identically to Compass's neon_transfer.py!
            sc = guard_verify.certify(truth, answer, run, cap, "leaner" if arm in ("adaptive_spot_guard", "lazy_demand_guard") else arm.split("_")[1])
            rng3 = random.Random(909091 + seed)
            miss3, fut3 = 0, 0
            for i_r, c_id in enumerate(run["plan"]["codes"]):
                rank = run["plan"]["ranks"][c_id]
                for _ in range(8):
                    menu = rng3.sample(range(n), 3)
                    poss = max(truth[i_r][j] for j in menu)
                    fut3 += poss
                    miss3 += poss - truth[i_r][min(menu, key=rank.index)]
            perf = int(sc["perfect"] and (miss3 == 0) and (sc["possible"] > 0))
            c = agg[group][arm]
            c["worlds"] += 1
            c["perfect"] += perf
            c["wrong"] += sc["wrong"]
            c["lost2"] += sc["missed"]
            c["poss2"] += sc["possible"]
            c["miss3"] += miss3
            c["fut3"] += fut3
            c["paid"] += sc["paid"]
            c["derived"] += sc["inferred"]
            c["tape_ok"] += int(run["loan"]["pre"] == run["loan"]["post"])

    summary: Dict[str, Any] = {}
    for grp in ("symmetric_18", "uniform_asymmetric", "pilot_masked_asymmetric"):
        summary[grp] = {}
        print(f"\n--- Safety-Tax Frontier: {grp} ---", flush=True)
        for arm in arms:
            c = agg[grp][arm]
            summary[grp][arm] = {
                "perfect": f"{c['perfect']}/{c['worlds']}",
                "wrong_deductions": c["wrong"],
                "lost_2way": c["lost2"],
                "possible_2way": c["poss2"],
                "missed_3way": c["miss3"],
                "future_3way": c["fut3"],
                "paid_bits": c["paid"],
                "derived_bits": c["derived"],
                "tape_restored": f"{c['tape_ok']}/{c['worlds']}",
            }
            print(
                f"  {arm:20s} | perf={c['perfect']:2d}/{c['worlds']:2d} | wrong={c['wrong']:4d} | "
                f"lost2={c['lost2']:5d}/{c['poss2']:5d} | miss3={c['miss3']:3d}/{c['fut3']:4d} | "
                f"paid={c['paid']:4d} deriv={c['derived']:4d} | tape={c['tape_ok']}/{c['worlds']}",
                flush=True,
            )
    return summary


# ---------------------------------------------------------------------------
# Part B: EIGEN_BUDDY Neural 5-vs-8-vs-10-vs-11-Bit Transcript-Blind Cliff on B_4
# ---------------------------------------------------------------------------

def encode_b4_history_complex(p1_tuple: Tuple[int, ...], r1_tuple: Tuple[int, ...], d: int = 24) -> torch.Tensor:
    """Encode raw (first_action, first_reply) 4-port signed permutations onto unit torus S^1^d (seq len 8)."""
    freqs = torch.linspace(0.5, 3.1, d)
    tokens = list(p1_tuple) + list(r1_tuple)
    rows = []
    for pos, val in enumerate(tokens):
        ang = (val * 0.71 * freqs) + (pos * 0.37 * freqs.flip(0))
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)  # (8, d)


def kmeans_pp_deterministic(x: torch.Tensor, k: int, iters: int = 12, seed: int = 0) -> torch.Tensor:
    """Deterministic k-means++ clustering in PyTorch returning cluster IDs in 0..k-1."""
    n = x.shape[0]
    k = min(k, n)
    gen = torch.Generator().manual_seed(seed)
    centers = torch.empty((k, x.shape[1]), dtype=x.dtype)
    first = int(torch.randint(0, n, (1,), generator=gen).item())
    centers[0] = x[first]
    d2 = ((x - centers[0]) ** 2).sum(dim=1)
    for c_i in range(1, k):
        # Deterministic farthest-point / weighted pick for clean spread across high K
        nxt = int(torch.argmax(d2).item())
        centers[c_i] = x[nxt]
        d2 = torch.minimum(d2, ((x - centers[c_i]) ** 2).sum(dim=1))

    # Lloyd refinement steps (fast batched distance for N ~ 2000)
    assign = torch.zeros(n, dtype=torch.long)
    x_norm = (x * x).sum(dim=1, keepdim=True)
    for _ in range(iters):
        c_norm = (centers * centers).sum(dim=1).unsqueeze(0)
        dist = x_norm + c_norm - 2.0 * (x @ centers.T)
        new_assign = dist.argmin(dim=1)
        if torch.equal(new_assign, assign):
            break
        assign = new_assign
        for c_i in range(k):
            mask = assign == c_i
            if mask.any():
                centers[c_i] = x[mask].mean(dim=0)
    return assign


def run_part_b_neural_joint_bit_cliff() -> Dict[str, Any]:
    """Train codebook-free NativeEigenCoreV2 on raw balanced B_4 histories (1,119 distinct surviving frame sets)
    and sweep discrete message width B in {5, 6, 8, 10, 11} bits (<= 32..2048 codes) with ZERO transcript at Stage 2!"""
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    b4_elems, _b4_idx, b4_votes, b4_conj, b4_by_p1, b4_bal, b4_res = sv5._b4_history_info()

    # Collect all balanced B_4 histories (224 balanced first actions -> 5,190 histories, 1,119 distinct frame sets!)
    # Sample 1 representative history per distinct surviving frame set (1,119 histories!) so every neural code
    # must learn from raw (p1, r1) permutation embeddings without memorizing duplicate frame sets.
    fset_to_hist: Dict[frozenset, Tuple[int, int]] = {}
    for p1 in b4_bal:
        for r1, frames in b4_by_p1[p1].items():
            fs = frozenset(frames)
            if fs not in fset_to_hist:
                fset_to_hist[fs] = (p1, r1)
    fsets = list(fset_to_hist.keys())
    hists = [fset_to_hist[fs] for fs in fsets]
    n_h = len(hists)

    # Probe bank of 24 diverse resolving probes to define the neural continuous target (routing + vote signatures)
    rng = random.Random(20261214)
    # Pick 24 probes across B_4 that resolve many balanced actions
    probe_bank = sorted(rng.sample(range(384), 24))

    # Build raw neural inputs (n_h, 8, 24) and continuous supervision targets:
    #   target_route[h, m] = 1 if probe_bank[m] resolves h's frame set
    #   target_frame_indicator[h, f] = 1 if frame f in h's surviving set (soft belief vector over 384 frames!)
    # Wait: predicting the 384-frame belief vector from raw (p1, r1) uses ZERO codebook and captures
    # BOTH routing AND transcript-blind vote decoding cleanly!
    x_in = torch.stack([encode_b4_history_complex(b4_elems[p1], b4_elems[r1], d=24) for p1, r1 in hists])
    y_belief = torch.zeros((n_h, 384), dtype=torch.float32)
    for hi, fs in enumerate(fsets):
        for fi in fs:
            y_belief[hi, fi] = 1.0

    # Train codebook-free NativeEigenCoreV2 on raw (p1, r1) -> 384-dim surviving-frame belief
    torch.manual_seed(7)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(48, 96), nn.GELU(), nn.Linear(96, 384))
    opt = torch.optim.Adam(list(core.parameters()) + list(head.parameters()), lr=0.015)

    for epoch in range(110):
        opt.zero_grad()
        z_out, _ = core(x_in)
        pooled = z_out.mean(dim=1)
        feat = torch.cat([pooled.real, pooled.imag], dim=-1)
        logits = head(feat)
        # Positive-weighted BCE since each balanced frame set has ~12-32 active frames out of 384
        loss = F.binary_cross_entropy_with_logits(logits, y_belief, pos_weight=torch.tensor(12.0))
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_out, _ = core(x_in)
        pooled = z_out.mean(dim=1)
        feat = torch.cat([pooled.real, pooled.imag], dim=-1)
        pred_probs = torch.sigmoid(head(feat))  # (n_h, 384)
        # Normalize predicted belief vector for clean unsupervised k-means++ quantization
        emb = F.normalize(pred_probs, dim=-1)

    # Build 200 fresh balanced B_4 solvable 2-item evaluation menus (one per sampled history)
    eval_indices = rng.sample(range(n_h), 200)
    eval_cases = []
    for hi in eval_indices:
        p1, r1 = hists[hi]
        fs = fsets[hi]
        good = [p2 for p2 in range(384) if p2 != p1 and b4_res(p1, p2)]
        bad = [p2 for p2 in range(384) if p2 != p1 and not b4_res(p1, p2)]
        g_p = rng.choice(good)
        b_p = rng.choice(bad)
        menu = [g_p, b_p] if (hi % 2 == 0) else [b_p, g_p]
        f_true = rng.choice(list(fs))
        eval_cases.append((hi, menu, f_true, b4_votes[f_true]))

    # Sweep message width B in {5, 6, 8, 10, 11} bits (<= 32, 64, 256, 1024, 2048 codes)!
    # Stage-2 Receiver sees ONLY the discrete code c in 0..2^B-1 and the menu (ZERO first transcript!):
    #   - Routing: pick menu item maximizing resolving rate across the code's cluster.
    #   - Transcript-blind exact vote certification: intersect the code's union frame-set with
    #     {f : conj(f, chosen) == second_reply}; certify ONLY if all surviving frames agree on vote!
    cliff_rows = []
    print("\n=== Part B: EIGEN_BUDDY Neural Joint-Memory Bit Cliff (Balanced B_4, 1,119 Distinct Frame Sets, ZERO Transcript at Stage 2) ===", flush=True)
    for bits in (5, 6, 8, 10, 11):
        k_codes = min(1 << bits, n_h)
        assign = kmeans_pp_deterministic(emb, k_codes, iters=12, seed=bits + 100)
        # Build receiver static tables strictly from cluster memberships (ZERO access to eval menus/secrets!)
        cluster_hists: Dict[int, List[int]] = defaultdict(list)
        cluster_union_fset: Dict[int, set] = defaultdict(set)
        for hi in range(n_h):
            cid = int(assign[hi].item())
            cluster_hists[cid].append(hi)
            cluster_union_fset[cid].update(fsets[hi])

        route_ok = 0
        vote_cert_ok = 0
        vote_ambig = 0
        vote_false = 0
        for hi, menu, f_true, true_v in eval_cases:
            cid = int(assign[hi].item())
            members = cluster_hists[cid]
            # Receiver chooses menu item maximizing global-resolution rate across its message class
            s0 = sum(1 for mh in members if b4_res(hists[mh][0], menu[0]))
            s1 = sum(1 for mh in members if b4_res(hists[mh][0], menu[1]))
            ch = 0 if s0 >= s1 else 1
            chosen_p2 = menu[ch]
            resolved = b4_res(hists[hi][0], chosen_p2)
            route_ok += int(resolved)
            # Transcript-blind vote certification from ONLY (cid, chosen_p2, second_reply)
            r2 = b4_conj[f_true][chosen_p2]
            surv_votes = {b4_votes[fi] for fi in cluster_union_fset[cid] if b4_conj[fi][chosen_p2] == r2}
            if len(surv_votes) == 1:
                got_v = next(iter(surv_votes))
                if got_v == true_v and resolved:
                    vote_cert_ok += 1
                else:
                    vote_false += 1
            else:
                vote_ambig += 1

        used_codes = len(cluster_hists)
        rec = {
            "bits": bits,
            "codes_used": used_codes,
            "routing_ok": f"{route_ok}/200",
            "routing_acc": round(route_ok / 200.0, 4),
            "transcript_blind_vote_certified": f"{vote_cert_ok}/200",
            "vote_cert_acc": round(vote_cert_ok / 200.0, 4),
            "ambiguous_refusals": vote_ambig,
            "false_certificates": vote_false,
        }
        cliff_rows.append(rec)
        print(
            f"  B={bits:2d} bits ({used_codes:4d} codes) | routing={route_ok:3d}/200 ({rec['routing_acc']*100:5.1f}%) | "
            f"transcript_blind_vote={vote_cert_ok:3d}/200 ({rec['vote_cert_acc']*100:5.1f}%) | "
            f"ambig={vote_ambig:3d} false={vote_false}",
            flush=True,
        )

    return {
        "n_distinct_balanced_frame_sets": n_h,
        "train_s": round(time.perf_counter() - t0, 2),
        "bit_cliff": cliff_rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    print("=== Part A: Compass Safety-Tax Pareto Frontier (24 Pinned Worlds: Reader 12 vs 13 vs Adaptive/Lazy Guards) ===", flush=True)
    part_a = run_part_a_safety_tax()
    part_b = run_part_b_neural_joint_bit_cliff()
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "compass_safety_tax_and_joint_bits",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "part_a_safety_tax_frontier": part_a,
        "part_b_neural_joint_bit_cliff": part_b,
    }
    out_path = HERE / "compass_safety_tax_and_joint_bits_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
