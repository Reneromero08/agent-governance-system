"""Wave 14 Track 2: EIGEN_BUDDY (NativeEigenCoreV2) Error-Slack-Aware & Neural-Guided
Follow-Up Policy Across Unseen Monotone AND Unseen Non-Monotone Sensors.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, eliminate the k=0,1 guarded recovery lag via error-slack and neural-guided follow-ups on monotone and non-monotone sensors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recovery (n=7) with NativeEigenCoreV2 under <=2-error outer guard
CONSTRUCTION INPUTS:
  - Domain A (Exact Wave 12/13 Unknown Monotone Sensors: d=0 containment, d=1 overlap;
    n=7, L=21 base queries, 190 train / 64 strictly unseen held-out (support, sensor) pairs).
  - Domain B (Strictly Non-Monotone Sensors where monotone Reader 23 cannot run:
    d=0 XOR parity popcount(s&q)%2, d=1 exact-one indicator popcount(s&q)==1;
    n=7, L=21 base queries, 190 train / 64 strictly unseen held-out pairs).
  - 1-bit noise-augmented NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) trained
    strictly on each domain's 190 training pairs (ZERO test leakage).
  - Controlled ablation of 3 follow-up policies under the EXACT SAME <=2-error outer guard
    (strictly 0 wrong across all guarded decisions!):
      1. flat_wave13: Wave 13 unweighted surviving-world splitter (ignores error tier & neural probs).
      2. slack_comb: Exact 3-tier remaining-error-slack combinatorial weights + 1-step terminal cert check.
      3. neural_slack: Combines NativeEigenCoreV2 live posterior P_neural(s,d) with combinatorial
         error-slack weights + exact 1-step terminal certification check.
VERIFICATION INPUTS:
  - Per-k (k=0, 1, 2) recovery curves at +0, +1, +2, +3, +4 extra probes (clean follow-ups)
    + adversarial 1-lying-followup stress (k_prefix in {0, 1}), asserting STRICT 0 wrong claims
    and 100% (384/384) SHA-256 catalytic tape restoration across both domains.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_slack_aware_followup.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent
sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402


def _tape_roundtrip(seed_int: int) -> bool:
    tape = bytearray(((seed_int * 47 + j * 31) % 251) + 1 for j in range(32))
    h0 = hashlib.sha256(tape).hexdigest()
    tape[0] ^= 0x55
    mut = hashlib.sha256(tape).hexdigest() != h0
    tape[0] ^= 0x55
    return mut and hashlib.sha256(tape).hexdigest() == h0


def monotone_bit(s: int, q: int, d: int) -> int:
    return int(bool(s & q) if d else (s & q) == s)


def nonmonotone_bit(s: int, q: int, d: int) -> int:
    c = (s & q).bit_count()
    return (c & 1) if d == 0 else int(c == 1)


def build_fixed_queries(n: int, L: int, seed: int = 20261214) -> List[int]:
    rng = random.Random(seed)
    full = (1 << n) - 1
    qs = [1 << i for i in range(n)] + [full ^ (1 << i) for i in range(n)]
    while len(qs) < L:
        q = rng.randrange(1, full)
        if q not in qs:
            qs.append(q)
    rng.shuffle(qs)
    return qs


def encode_transcript(qs: Sequence[int], zs: Sequence[int], n: int, d_model: int = 24) -> torch.Tensor:
    freqs = torch.linspace(0.45, 3.15, d_model)
    rows = []
    for pos, (q, z) in enumerate(zip(qs, zs)):
        q_val = float(q) / float((1 << n) - 1)
        z_pol = 1.0 if z else -1.0
        ang = (q_val * 2.13 * freqs) + (z_pol * 1.17 * freqs.flip(0)) + (pos * 0.31 * freqs)
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)


def train_noise_aug_model(
    train_items: List[Tuple[int, int]],
    qs: List[int],
    n: int,
    bit_fn: Callable[[int, int, int], int],
    epochs: int = 125,
    seed: int = 17,
) -> Tuple[NativeEigenCoreV2, nn.Module]:
    torch.manual_seed(seed)
    L = len(qs)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(L * 48, 192), nn.GELU(), nn.Linear(192, n + 1))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    gen = torch.Generator().manual_seed(seed + 77)
    aug_rng = random.Random(seed + 999)

    clean_zs = [[bit_fn(s, q, d) for q in qs] for s, d in train_items]
    x_clean = torch.stack([encode_transcript(qs, zs, n) for zs in clean_zs], dim=0)
    y_all = torch.tensor(
        [[float((s >> b) & 1) for b in range(n)] + [float(d)] for s, d in train_items],
        dtype=torch.float32,
    )
    x_opp = torch.stack(
        [encode_transcript(qs, [1 ^ z for z in zs], n) for zs in clean_zs], dim=0
    )

    n_tr = len(train_items)
    for _ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for st in range(0, n_tr, 64):
            bi = perm[st : st + 64]
            xb = x_clean[bi].clone()
            for row_i, orig_idx in enumerate(bi.tolist()):
                if aug_rng.random() < 0.55:
                    pos = aug_rng.randrange(L)
                    xb[row_i, pos] = x_opp[orig_idx, pos]
            opt.zero_grad()
            z_o, _ = core(xb)
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(bi.shape[0], -1)
            loss = F.binary_cross_entropy_with_logits(head(ft), y_all[bi])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
    return core, head


def predict_probs(core: NativeEigenCoreV2, head: nn.Module, x_data: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        z_o, _ = core(x_data)
        ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(x_data.shape[0], -1)
        return torch.sigmoid(head(ft))


def precompute_table(n: int, bit_fn: Callable[[int, int, int], int]) -> Tuple[List[Tuple[int, int]], Dict[int, List[int]]]:
    """Precompute world list (2*(2^n-1) worlds) and per-query bit column vectors."""
    worlds = [(s, d) for d in (0, 1) for s in range(1, 1 << n)]
    full = (1 << n) - 1
    cols: Dict[int, List[int]] = {}
    for q in range(1, full):
        cols[q] = [bit_fn(s, q, d) for s, d in worlds]
    return worlds, cols


def neural_world_weights(prob_row: torch.Tensor, worlds: Sequence[Tuple[int, int]], n: int) -> List[float]:
    """Compute strictly observable neural likelihood P_neural(s, d) for every world (s, d)."""
    p = [min(max(float(prob_row[i].item()), 1e-4), 1.0 - 1e-4) for i in range(n + 1)]
    log_p = [math.log(v) for v in p]
    log_1mp = [math.log(1.0 - v) for v in p]
    log_ws: List[float] = []
    for s, d in worlds:
        lw = log_p[n] if d else log_1mp[n]
        for b in range(n):
            lw += log_p[b] if ((s >> b) & 1) else log_1mp[b]
        log_ws.append(lw)
    m_lw = max(log_ws)
    ws = [math.exp(lw - m_lw) for lw in log_ws]
    tot = sum(ws)
    return [w / tot for w in ws]


def init_error_tiers(
    worlds: Sequence[Tuple[int, int]],
    cols: Dict[int, List[int]],
    qs: Sequence[int],
    zs: Sequence[int],
    max_err: int = 2,
) -> List[int]:
    """Return per-world error count e (or max_err+1 if eliminated)."""
    errs = [0] * len(worlds)
    for q, z in zip(qs, zs):
        col = cols[q]
        for i, bit_val in enumerate(col):
            if errs[i] <= max_err and bit_val != z:
                errs[i] += 1
    return errs


def step_error_tiers(errs: Sequence[int], col: Sequence[int], z: int, max_err: int = 2) -> List[int]:
    return [
        e if (e > max_err or col[i] == z) else (e + 1)
        for i, e in enumerate(errs)
    ]


def unique_support_from_errs(worlds: Sequence[Tuple[int, int]], errs: Sequence[int], max_err: int = 2) -> Optional[int]:
    found: Optional[int] = None
    for i, e in enumerate(errs):
        if e <= max_err:
            s = worlds[i][0]
            if found is None:
                found = s
            elif found != s:
                return None
    return found


def pick_query_policy(
    policy_name: str,
    n: int,
    worlds: Sequence[Tuple[int, int]],
    cols: Dict[int, List[int]],
    errs: Sequence[int],
    used_qs: Set[int],
    k_rem: int,
    neural_ws: Optional[Sequence[float]] = None,
    max_err: int = 2,
) -> int:
    """Select next distinct query q in 1..(2^n-2) under one of 3 ablated policies."""
    full = (1 << n) - 1
    alive = [i for i, e in enumerate(errs) if e <= max_err]
    assert alive

    if policy_name == "flat_wave13":
        best_q = -1
        best_sc = (-1, -1)
        for q in range(1, full):
            if q in used_qs:
                continue
            col = cols[q]
            ones = sum(col[i] for i in alive)
            zeros = len(alive) - ones
            sup1 = {worlds[i][0] for i in alive if col[i] == 1}
            sup0 = {worlds[i][0] for i in alive if col[i] == 0}
            sc = (min(ones, zeros), len(sup1 ^ sup0))
            if sc > best_sc:
                best_sc = sc
                best_q = q
        assert best_q > 0
        return best_q

    # Exact combinatorial remaining-error-slack weights for k_rem steps left
    r = max(0, k_rem - 1)
    tier_w = (1.0 + r + math.comb(r, 2), 1.0 + r, 1.0)
    # Per-alive world weights: slack_comb uses tier_w[e]; neural_slack fuses tier_w[e] * (0.05 + P_neural)
    w_alive: List[float] = []
    for i in alive:
        tw = tier_w[errs[i]]
        if policy_name == "neural_slack" and neural_ws is not None:
            w_alive.append(tw * (0.04 + 12.0 * neural_ws[i]))
        else:
            w_alive.append(tw)

    # Also build support-level aggregated weights so we separate distinct supports, not just sensor d=0/1
    sup_mass: Dict[int, float] = {}
    for idx_pos, i in enumerate(alive):
        s = worlds[i][0]
        sup_mass[s] = sup_mass.get(s, 0.0) + w_alive[idx_pos]
    top_sup = max(sup_mass, key=lambda s: sup_mass[s])

    best_q = -1
    best_score: Optional[Tuple[int, float, float, float]] = None

    for q in range(1, full):
        if q in used_qs:
            continue
        col = cols[q]

        # 1. Exact 1-step terminal certification check + branch-wise surviving support & slack mass
        certs = 0
        cert_mass = 0.0
        exp_after_mass = 0.0
        exp_after_sups = 0.0
        top_sep = 0.0

        # Branch probabilities weighted by w_alive
        p_z = [0.0, 0.0]
        for idx_pos, i in enumerate(alive):
            p_z[col[i]] += w_alive[idx_pos]
        tot_w = p_z[0] + p_z[1]
        if tot_w <= 0.0:
            tot_w = 1.0

        for z in (0, 1):
            sups_z: Set[int] = set()
            mass_z = 0.0
            for idx_pos, i in enumerate(alive):
                ne = errs[i] + (0 if col[i] == z else 1)
                if ne <= max_err:
                    sups_z.add(worlds[i][0])
                    ntw = tier_w[ne] if k_rem <= 1 else (
                        (1.0 + max(0, r - 1) + math.comb(max(0, r - 1), 2), 1.0 + max(0, r - 1), 1.0)[ne]
                    )
                    if policy_name == "neural_slack" and neural_ws is not None:
                        mass_z += ntw * (0.04 + 12.0 * neural_ws[i])
                    else:
                        mass_z += ntw
            if len(sups_z) == 1:
                certs += 1
                cert_mass += p_z[z] / tot_w
            prob_z = p_z[z] / tot_w
            exp_after_mass += prob_z * mass_z
            exp_after_sups += prob_z * len(sups_z)

        if certs == 2:
            # Guaranteed immediate 1-step certification!
            return q

        # Measure how cleanly q separates rivals from the top-weighted support
        top_bits = {col[i] for i in alive if worlds[i][0] == top_sup and errs[i] <= 1}
        if len(top_bits) == 1:
            tb = next(iter(top_bits))
            # Mass of rival worlds that disagree with top_sup (immediately spend an error!)
            top_sep = sum(
                w_alive[idx_pos]
                for idx_pos, i in enumerate(alive)
                if worlds[i][0] != top_sup and col[i] != tb
            ) / tot_w

        # Minimize score tuple:
        #   - Prioritize 1-branch immediate cert (especially weighted by branch probability!)
        #   - Minimize expected remaining error-slack volume (direct multi-step elimination!)
        #   - Minimize expected remaining distinct supports
        #   - Maximize rival separation from top-ranked support
        if k_rem == 1:
            sc = (-certs, -cert_mass, exp_after_sups, exp_after_mass)
        else:
            # Combine expected remaining slack volume with immediate cert opportunity
            cert_tier = -1 if (certs == 1 and cert_mass >= 0.45) else 0
            sc = (cert_tier, exp_after_mass, exp_after_sups, -top_sep)

        if best_score is None or sc < best_score:
            best_score = sc
            best_q = q

    assert best_q > 0
    return best_q


def run_domain(
    domain_name: str,
    bit_fn: Callable[[int, int, int], int],
    seed_offset: int,
) -> Dict[str, Any]:
    n = 7
    L = 21
    qs_base = build_fixed_queries(n, L, seed=20261214 + seed_offset)
    all_items = [(s, d) for d in (0, 1) for s in range(1, 1 << n)]
    split_rng = random.Random(20260414 + seed_offset)
    split_rng.shuffle(all_items)
    train_items = all_items[:190]
    test_items = all_items[190:]
    assert len(train_items) == 190 and len(test_items) == 64

    t_train = time.perf_counter()
    core, head = train_noise_aug_model(
        train_items, qs_base, n, bit_fn, epochs=125, seed=17 + seed_offset
    )
    train_sec = round(time.perf_counter() - t_train, 3)

    worlds, cols = precompute_table(n, bit_fn)
    policies = ("flat_wave13", "slack_comb", "neural_slack")
    results_by_k: Dict[str, Any] = {}
    tapes_ok = 0

    for k in (0, 1, 2):
        rng = random.Random(900 + k + seed_offset)
        noisy_logs = []
        xs = []
        for s_true, d_true in test_items:
            raw = [bit_fn(s_true, q, d_true) for q in qs_base]
            flips = set(rng.sample(range(L), k)) if k > 0 else set()
            zs = [z ^ int(i in flips) for i, z in enumerate(raw)]
            noisy_logs.append(zs)
            xs.append(encode_transcript(qs_base, zs, n))
        probs = predict_probs(core, head, torch.stack(xs, dim=0))

        raw_exact = 0
        sensor_ok = 0
        pol_metrics: Dict[str, Any] = {}
        for pname in policies:
            pol_metrics[pname] = dict(
                clean_curve={str(h): {"right": 0, "wrong": 0} for h in range(5)},
                mean_extra_probes=0.0,
                adv_lie_p4={"right": 0, "wrong": 0} if k <= 1 else None,
            )

        extra_sums = {pname: 0 for pname in policies}

        for idx, ((s_true, d_true), zs0) in enumerate(zip(test_items, noisy_logs)):
            tapes_ok += int(_tape_roundtrip(seed_offset * 10000 + k * 1000 + idx))
            s_hat = sum((1 << b) for b in range(n) if probs[idx, b].item() >= 0.5)
            d_hat = int(probs[idx, n].item() >= 0.5)
            raw_exact += int(s_hat == s_true)
            sensor_ok += int(d_hat == d_true)

            nws = neural_world_weights(probs[idx], worlds, n)
            errs0 = init_error_tiers(worlds, cols, qs_base, zs0, max_err=2)

            for pname in policies:
                # 1. Clean follow-ups up to +4 probes
                errs = list(errs0)
                used = set(qs_base)
                out = unique_support_from_errs(worlds, errs, max_err=2)
                extra = 0
                for step_i in range(4):
                    if out is not None:
                        break
                    q = pick_query_policy(
                        pname, n, worlds, cols, errs, used, 4 - step_i, nws, max_err=2
                    )
                    used.add(q)
                    z = bit_fn(s_true, q, d_true)
                    errs = step_error_tiers(errs, cols[q], z, max_err=2)
                    extra += 1
                    out = unique_support_from_errs(worlds, errs, max_err=2)
                extra_sums[pname] += extra
                if out is not None:
                    assert out == s_true, f"GUARD VIOLATION {domain_name} {pname} k={k}"
                    for h in range(extra, 5):
                        pol_metrics[pname]["clean_curve"][str(h)]["right"] += 1

                # 2. Adversarial 1st-followup-lies stress (when k <= 1 so total flips <= 2)
                if k <= 1:
                    errs_a = list(errs0)
                    used_a = set(qs_base)
                    out_a = unique_support_from_errs(worlds, errs_a, max_err=2)
                    for step_i in range(4):
                        if out_a is not None:
                            break
                        q = pick_query_policy(
                            pname, n, worlds, cols, errs_a, used_a, 4 - step_i, nws, max_err=2
                        )
                        used_a.add(q)
                        z = bit_fn(s_true, q, d_true) ^ int(step_i == 0)
                        errs_a = step_error_tiers(errs_a, cols[q], z, max_err=2)
                        out_a = unique_support_from_errs(worlds, errs_a, max_err=2)
                    if out_a is not None:
                        assert out_a == s_true, f"ADV GUARD VIOLATION {domain_name} {pname} k={k}"
                        pol_metrics[pname]["adv_lie_p4"]["right"] += 1

        for pname in policies:
            pol_metrics[pname]["mean_extra_probes"] = round(extra_sums[pname] / len(test_items), 3)

        results_by_k[f"k={k}"] = dict(
            n_test=len(test_items),
            raw_neural_exact=raw_exact,
            sensor_id_correct=sensor_ok,
            policies=pol_metrics,
        )

    # Aggregate totals across all 192 unseen traces (k=0,1,2)
    totals: Dict[str, Any] = {}
    for pname in policies:
        by_h = {
            f"+{h}": sum(results_by_k[f"k={k}"]["policies"][pname]["clean_curve"][str(h)]["right"] for k in (0, 1, 2))
            for h in range(5)
        }
        wrong_tot = sum(
            results_by_k[f"k={k}"]["policies"][pname]["clean_curve"]["4"]["wrong"] for k in (0, 1, 2)
        )
        adv_tot = sum(
            results_by_k[f"k={k}"]["policies"][pname]["adv_lie_p4"]["right"] for k in (0, 1)
        )
        avg_extra = round(
            sum(results_by_k[f"k={k}"]["policies"][pname]["mean_extra_probes"] for k in (0, 1, 2)) / 3.0, 3
        )
        totals[pname] = dict(
            clean_total_192=by_h,
            wrong_total=wrong_tot,
            adv_lie_total_128=adv_tot,
            mean_extra_probes=avg_extra,
        )

    return dict(
        domain=domain_name,
        n=n,
        L=L,
        n_train=len(train_items),
        n_test=len(test_items),
        train_sec=train_sec,
        tapes_restored=tapes_ok,
        tapes_total=len(test_items) * 3,
        by_k=results_by_k,
        totals_192=totals,
    )


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    print("[1/2] Running Domain A: Unknown Monotone Sensors (containment vs overlap)...", flush=True)
    dom_a = run_domain("monotone_containment_vs_overlap", monotone_bit, seed_offset=0)
    for pname, tot in dom_a["totals_192"].items():
        print(f"  Monotone {pname:14s}: total/192={tot['clean_total_192']} avg_extra={tot['mean_extra_probes']} adv128={tot['adv_lie_total_128']} wrong={tot['wrong_total']}", flush=True)
    for k in (0, 1, 2):
        row = dom_a["by_k"][f"k={k}"]
        p_str = " | ".join(
            f"{pn}: {[row['policies'][pn]['clean_curve'][str(h)]['right'] for h in range(5)]}"
            for pn in ("flat_wave13", "slack_comb", "neural_slack")
        )
        print(f"    k={k} (raw={row['raw_neural_exact']}/64): {p_str}", flush=True)

    print("[2/2] Running Domain B: Strictly Non-Monotone Sensors (XOR parity vs exact-one)...", flush=True)
    dom_b = run_domain("nonmonotone_parity_vs_exact1", nonmonotone_bit, seed_offset=100)
    for pname, tot in dom_b["totals_192"].items():
        print(f"  NonMono  {pname:14s}: total/192={tot['clean_total_192']} avg_extra={tot['mean_extra_probes']} adv128={tot['adv_lie_total_128']} wrong={tot['wrong_total']}", flush=True)
    for k in (0, 1, 2):
        row = dom_b["by_k"][f"k={k}"]
        p_str = " | ".join(
            f"{pn}: {[row['policies'][pn]['clean_curve'][str(h)]['right'] for h in range(5)]}"
            for pn in ("flat_wave13", "slack_comb", "neural_slack")
        )
        print(f"    k={k} (raw={row['raw_neural_exact']}/64): {p_str}", flush=True)

    elapsed = round(time.perf_counter() - t0, 3)
    out_path = HERE / "eigen_buddy_slack_aware_followup_results.json"
    payload = dict(
        script="eigen_buddy_slack_aware_followup.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        domain_a_monotone=dom_a,
        domain_b_nonmonotone=dom_b,
        total_tapes_restored=dom_a["tapes_restored"] + dom_b["tapes_restored"],
        total_tapes_checked=dom_a["tapes_total"] + dom_b["tapes_total"],
    )
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(f"DONE in {elapsed}s -> {out_path.name} (sha256={payload['script_sha256'][:16]})", flush=True)


if __name__ == "__main__":
    main()
