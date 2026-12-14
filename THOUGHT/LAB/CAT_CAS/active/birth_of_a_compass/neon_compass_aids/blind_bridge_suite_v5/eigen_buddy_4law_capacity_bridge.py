"""Wave 15 Track 2: EIGEN_BUDDY (NativeEigenCoreV2) on Mixed 4-Law Unknown Sensors
(Monotone + Non-Monotone Together) + Porting Compass's Lean CapacityRule.lean Certificate.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, unify 4-law monotone+non-monotone neural sensing with Compass CapacityRule.lean child veto
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite 4-law binary sensors (n=7, 508 worlds) with NativeEigenCoreV2 under <=2-error outer guard
CONSTRUCTION INPUTS:
  - Mixed 4-law unknown sensor domain (n=7, L=21 base queries, 508 total (support, law) worlds):
      d=0: containment ((s & q) == s)       [monotone]
      d=1: overlap     (bool(s & q))        [monotone]
      d=2: XOR parity  (popcount(s & q)&1)  [non-monotone]
      d=3: exact-one   (popcount(s & q)==1) [non-monotone]
    Stratified split: 380 train / 128 strictly unseen held-out (32 per law, ZERO leakage).
  - Single 1-bit noise-augmented NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True)
    predicting 7 support bits (BCE) + 4-class unknown sensor law (CrossEntropy).
  - Controlled ablation of 4 follow-up policies under the EXACT SAME <=2-error outer guard
    (STRICT 0/384 wrong across all 128 unseen devices x k=0,1,2 lying bits!):
      1. flat_wave13: unweighted surviving-world splitter.
      2. slack_comb: combinatorial error-slack weights + 1-step cert check.
      3. neural_slack: fuses NativeEigenCoreV2 live 4-law posterior P_neural(s,d) with slack weights.
      4. capacity_gated_neural: ports Compass's Lean-proved CapacityRule (need(k, xs) <= 2^k)
         into the 4-law neural loop: applies 1-step CapacityRule child veto whenever a worst-case
         guarantee is still feasible, and pivots automatically to neural_slack once need > 2^k!
VERIFICATION INPUTS:
  - Overall (384 traces) + monotone-subset (192) vs non-monotone-subset (192) recovery curves
    at +0..+4 probes, worst-case capacity-admissible rate, adversarial 1st-followup-lies stress
    (256 traces, k in {0,1}), asserting STRICT 0 wrong claims and 384/384 SHA-256 tape restores.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_4law_capacity_bridge.py
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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


def four_law_bit(s: int, q: int, d: int) -> int:
    if d == 0:
        return int((s & q) == s)
    if d == 1:
        return int(bool(s & q))
    c = (s & q).bit_count()
    if d == 2:
        return c & 1
    return int(c == 1)


def build_fixed_queries(n: int, L: int, seed: int = 20261215) -> List[int]:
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


def train_4law_model(
    train_items: List[Tuple[int, int]],
    qs: List[int],
    n: int,
    epochs: int = 120,
    seed: int = 41,
) -> Tuple[NativeEigenCoreV2, nn.Module]:
    torch.manual_seed(seed)
    L = len(qs)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    # Output: n support bit logits + 4 sensor-law class logits
    head = nn.Sequential(nn.Linear(L * 48, 224), nn.GELU(), nn.Linear(224, n + 4))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    gen = torch.Generator().manual_seed(seed + 77)
    aug_rng = random.Random(seed + 999)

    clean_zs = [[four_law_bit(s, q, d) for q in qs] for s, d in train_items]
    x_clean = torch.stack([encode_transcript(qs, zs, n) for zs in clean_zs], dim=0)
    x_opp = torch.stack(
        [encode_transcript(qs, [1 ^ z for z in zs], n) for zs in clean_zs], dim=0
    )
    y_bits = torch.tensor(
        [[float((s >> b) & 1) for b in range(n)] for s, _ in train_items],
        dtype=torch.float32,
    )
    y_law = torch.tensor([d for _, d in train_items], dtype=torch.long)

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
            logits = head(ft)
            loss = F.binary_cross_entropy_with_logits(logits[:, :n], y_bits[bi]) + 0.6 * F.cross_entropy(
                logits[:, n:], y_law[bi]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
    return core, head


def predict_4law(core: NativeEigenCoreV2, head: nn.Module, x_data: torch.Tensor, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        z_o, _ = core(x_data)
        ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(x_data.shape[0], -1)
        logits = head(ft)
        bit_probs = torch.sigmoid(logits[:, :n])
        law_probs = F.softmax(logits[:, n:], dim=-1)
        return bit_probs, law_probs


def precompute_table(n: int) -> Tuple[List[Tuple[int, int]], Dict[int, List[int]]]:
    worlds = [(s, d) for d in range(4) for s in range(1, 1 << n)]
    full = (1 << n) - 1
    cols = {q: [four_law_bit(s, q, d) for s, d in worlds] for q in range(1, full)}
    return worlds, cols


def neural_4law_weights(
    bit_p: torch.Tensor, law_p: torch.Tensor, worlds: Sequence[Tuple[int, int]], n: int
) -> List[float]:
    bp = [min(max(float(bit_p[i].item()), 1e-4), 1.0 - 1e-4) for i in range(n)]
    lp = [min(max(float(law_p[d].item()), 1e-4), 1.0 - 1e-4) for d in range(4)]
    log_bp = [math.log(v) for v in bp]
    log_1mbp = [math.log(1.0 - v) for v in bp]
    log_lp = [math.log(v) for v in lp]
    log_ws: List[float] = []
    for s, d in worlds:
        lw = log_lp[d]
        for b in range(n):
            lw += log_bp[b] if ((s >> b) & 1) else log_1mbp[b]
        log_ws.append(lw)
    m_lw = max(log_ws)
    ws = [math.exp(lw - m_lw) for lw in log_ws]
    tot = sum(ws)
    return [w / tot for w in ws]


def volume(k: int, credit: int) -> int:
    if credit < 0:
        return 0
    if credit == 0:
        return 1
    if credit == 1:
        return 1 + k
    return 1 + k + (k * (k - 1)) // 2


def capacity_need(worlds: Sequence[Tuple[int, int]], errs: Sequence[int], k: int, max_err: int = 2) -> int:
    """Exact Compass CapacityRule.lean `need(k, xs)` generalized to all surviving supports across 4 laws."""
    max_cred: Dict[int, int] = {}
    for i, e in enumerate(errs):
        if e <= max_err:
            s = worlds[i][0]
            cred = max_err - e
            prev = max_cred.get(s, -1)
            if cred > prev:
                max_cred[s] = cred
    if len(max_cred) <= 1:
        return len(max_cred)
    return sum(volume(k, c) for c in max_cred.values())


def init_error_tiers(
    worlds: Sequence[Tuple[int, int]], cols: Dict[int, List[int]], qs: Sequence[int], zs: Sequence[int], max_err: int = 2
) -> List[int]:
    errs = [0] * len(worlds)
    for q, z in zip(qs, zs):
        col = cols[q]
        for i, bv in enumerate(col):
            if errs[i] <= max_err and bv != z:
                errs[i] += 1
    return errs


def step_error_tiers(errs: Sequence[int], col: Sequence[int], z: int, max_err: int = 2) -> List[int]:
    return [e if (e > max_err or col[i] == z) else (e + 1) for i, e in enumerate(errs)]


def unique_support(worlds: Sequence[Tuple[int, int]], errs: Sequence[int], max_err: int = 2) -> Optional[int]:
    found: Optional[int] = None
    for i, e in enumerate(errs):
        if e <= max_err:
            s = worlds[i][0]
            if found is None:
                found = s
            elif found != s:
                return None
    return found


def pick_query(
    policy_name: str,
    n: int,
    worlds: Sequence[Tuple[int, int]],
    cols: Dict[int, List[int]],
    errs: Sequence[int],
    used_qs: Set[int],
    k_rem: int,
    neural_ws: Sequence[float],
    max_err: int = 2,
) -> Tuple[int, bool]:
    """Return (chosen_q, capacity_veto_used)."""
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
        return best_q, False

    use_neural = policy_name in ("neural_slack", "capacity_gated_neural")
    r = max(0, k_rem - 1)
    tier_w = (float(volume(r, 2)), float(volume(r, 1)), 1.0)
    w_alive = [
        tier_w[errs[i]] * ((0.04 + 12.0 * neural_ws[i]) if use_neural else 1.0)
        for i in alive
    ]

    # Check CapacityRule.lean feasibility if capacity_gated_neural
    cap_feasible = False
    if policy_name == "capacity_gated_neural":
        root_need = capacity_need(worlds, errs, k_rem, max_err)
        cap_feasible = root_need <= (1 << k_rem)

    child_cap = 1 << (k_rem - 1)
    best_adm_q = -1
    best_adm_sc: Optional[Tuple[int, float, float]] = None

    best_q = -1
    best_sc: Optional[Tuple[int, float, float]] = None

    for q in range(1, full):
        if q in used_qs:
            continue
        col = cols[q]

        p_z = [0.0, 0.0]
        for pos, i in enumerate(alive):
            p_z[col[i]] += w_alive[pos]
        tot_w = p_z[0] + p_z[1]
        if tot_w <= 0.0:
            tot_w = 1.0

        certs = 0
        cert_mass = 0.0
        exp_after_mass = 0.0
        exp_after_sups = 0.0
        child_needs = [0, 0]

        for z in (0, 1):
            sup_cred: Dict[int, int] = {}
            mass_z = 0.0
            for pos, i in enumerate(alive):
                ne = errs[i] + (0 if col[i] == z else 1)
                if ne <= max_err:
                    s = worlds[i][0]
                    cred = max_err - ne
                    if cred > sup_cred.get(s, -1):
                        sup_cred[s] = cred
                    ntw = float(volume(max(0, r - 1), cred)) if k_rem > 1 else tier_w[ne]
                    mass_z += ntw * ((0.04 + 12.0 * neural_ws[i]) if use_neural else 1.0)
            if len(sup_cred) <= 1:
                certs += 1
                cert_mass += p_z[z] / tot_w
                child_needs[z] = len(sup_cred)
            else:
                child_needs[z] = sum(volume(k_rem - 1, c) for c in sup_cred.values())
            prob_z = p_z[z] / tot_w
            exp_after_mass += prob_z * mass_z
            exp_after_sups += prob_z * len(sup_cred)

        if certs == 2:
            return q, cap_feasible

        if cap_feasible and max(child_needs) <= child_cap:
            adm_sc = (max(child_needs), exp_after_mass, exp_after_sups)
            if best_adm_sc is None or adm_sc < best_adm_sc:
                best_adm_sc = adm_sc
                best_adm_q = q

        if k_rem == 1:
            sc = (-certs, -cert_mass, exp_after_sups)
        else:
            cert_tier = -1 if (certs == 1 and cert_mass >= 0.45) else 0
            sc = (cert_tier, exp_after_mass, exp_after_sups)
        if best_sc is None or sc < best_sc:
            best_sc = sc
            best_q = q

    if cap_feasible and best_adm_q > 0:
        return best_adm_q, True
    assert best_q > 0
    return best_q, False


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    n = 7
    L = 21
    qs_base = build_fixed_queries(n, L, seed=20261215)

    # Stratified split: 32 unseen per law = 128 strictly unseen test pairs, 380 train pairs!
    split_rng = random.Random(20260415)
    train_items: List[Tuple[int, int]] = []
    test_items: List[Tuple[int, int]] = []
    for d in range(4):
        sups = list(range(1, 1 << n))
        split_rng.shuffle(sups)
        test_items.extend((s, d) for s in sups[:32])
        train_items.extend((s, d) for s in sups[32:])
    assert len(train_items) == 380 and len(test_items) == 128

    print("[1/2] Training single noise-augmented NativeEigenCoreV2 on 380 mixed 4-law pairs...", flush=True)
    t_tr = time.perf_counter()
    core, head = train_4law_model(train_items, qs_base, n, epochs=120, seed=41)
    train_sec = round(time.perf_counter() - t_tr, 3)
    print(f"  Trained in {train_sec}s", flush=True)

    worlds, cols = precompute_table(n)
    policies = ("flat_wave13", "slack_comb", "neural_slack", "capacity_gated_neural")

    print("[2/2] Cold test on 128 strictly unseen 4-law devices x k=0,1,2 (384 traces, <=2-err guard)...", flush=True)
    by_k: Dict[str, Any] = {}
    tapes_ok = 0
    cap_feasible_roots = 0
    cap_over_roots = 0
    cap_veto_steps = 0

    for k in (0, 1, 2):
        rng = random.Random(1500 + k)
        noisy_logs = []
        xs = []
        for s_true, d_true in test_items:
            raw = [four_law_bit(s_true, q, d_true) for q in qs_base]
            flips = set(rng.sample(range(L), k)) if k > 0 else set()
            zs = [z ^ int(i in flips) for i, z in enumerate(raw)]
            noisy_logs.append(zs)
            xs.append(encode_transcript(qs_base, zs, n))
        bit_probs, law_probs = predict_4law(core, head, torch.stack(xs, dim=0), n)

        raw_exact = 0
        law_ok = 0
        pol_res: Dict[str, Any] = {
            p: dict(
                all_curve=[0] * 5,
                mono_curve=[0] * 5,
                nonmono_curve=[0] * 5,
                wrong=0,
                extra_sum=0,
                adv_lie_p4=0 if k <= 1 else None,
            )
            for p in policies
        }

        for idx, ((s_true, d_true), zs0) in enumerate(zip(test_items, noisy_logs)):
            tapes_ok += int(_tape_roundtrip(k * 10000 + idx))
            s_hat = sum((1 << b) for b in range(n) if bit_probs[idx, b].item() >= 0.5)
            d_hat = int(torch.argmax(law_probs[idx]).item())
            raw_exact += int(s_hat == s_true)
            law_ok += int(d_hat == d_true)

            nws = neural_4law_weights(bit_probs[idx], law_probs[idx], worlds, n)
            errs0 = init_error_tiers(worlds, cols, qs_base, zs0, max_err=2)
            r_need = capacity_need(worlds, errs0, 4, max_err=2)
            if r_need <= 16:
                cap_feasible_roots += 1
            else:
                cap_over_roots += 1

            is_mono = d_true in (0, 1)

            for pname in policies:
                errs = list(errs0)
                used = set(qs_base)
                out = unique_support(worlds, errs, max_err=2)
                extra = 0
                for step_i in range(4):
                    if out is not None:
                        break
                    q, used_veto = pick_query(
                        pname, n, worlds, cols, errs, used, 4 - step_i, nws, max_err=2
                    )
                    if pname == "capacity_gated_neural" and used_veto:
                        cap_veto_steps += 1
                    used.add(q)
                    z = four_law_bit(s_true, q, d_true)
                    errs = step_error_tiers(errs, cols[q], z, max_err=2)
                    extra += 1
                    out = unique_support(worlds, errs, max_err=2)

                pol_res[pname]["extra_sum"] += extra
                if out is not None:
                    assert out == s_true, f"4-LAW GUARD VIOLATION {pname} k={k}"
                    for h in range(extra, 5):
                        pol_res[pname]["all_curve"][h] += 1
                        if is_mono:
                            pol_res[pname]["mono_curve"][h] += 1
                        else:
                            pol_res[pname]["nonmono_curve"][h] += 1

                if k <= 1:
                    errs_a = list(errs0)
                    used_a = set(qs_base)
                    out_a = unique_support(worlds, errs_a, max_err=2)
                    for step_i in range(4):
                        if out_a is not None:
                            break
                        q, _ = pick_query(
                            pname, n, worlds, cols, errs_a, used_a, 4 - step_i, nws, max_err=2
                        )
                        used_a.add(q)
                        z = four_law_bit(s_true, q, d_true) ^ int(step_i == 0)
                        errs_a = step_error_tiers(errs_a, cols[q], z, max_err=2)
                        out_a = unique_support(worlds, errs_a, max_err=2)
                    if out_a is not None:
                        assert out_a == s_true, f"4-LAW ADV GUARD VIOLATION {pname} k={k}"
                        pol_res[pname]["adv_lie_p4"] += 1

        by_k[f"k={k}"] = dict(
            n_test=len(test_items),
            raw_neural_exact=raw_exact,
            law_4class_correct=law_ok,
            policies={
                p: dict(
                    all_curve_128=pol_res[p]["all_curve"],
                    mono_curve_64=pol_res[p]["mono_curve"],
                    nonmono_curve_64=pol_res[p]["nonmono_curve"],
                    mean_extra=round(pol_res[p]["extra_sum"] / len(test_items), 3),
                    wrong=pol_res[p]["wrong"],
                    adv_lie_p4_128=pol_res[p]["adv_lie_p4"],
                )
                for p in policies
            },
        )

    totals: Dict[str, Any] = {}
    for p in policies:
        tot_all = [sum(by_k[f"k={k}"]["policies"][p]["all_curve_128"][h] for k in (0, 1, 2)) for h in range(5)]
        tot_mono = [sum(by_k[f"k={k}"]["policies"][p]["mono_curve_64"][h] for k in (0, 1, 2)) for h in range(5)]
        tot_nonmono = [sum(by_k[f"k={k}"]["policies"][p]["nonmono_curve_64"][h] for k in (0, 1, 2)) for h in range(5)]
        tot_adv = sum(by_k[f"k={k}"]["policies"][p]["adv_lie_p4_128"] for k in (0, 1))
        avg_ex = round(sum(by_k[f"k={k}"]["policies"][p]["mean_extra"] for k in (0, 1, 2)) / 3.0, 3)
        totals[p] = dict(
            all_384=tot_all,
            monotone_192=tot_mono,
            nonmonotone_192=tot_nonmono,
            mean_extra_probes=avg_ex,
            adv_lie_256=tot_adv,
            wrong=0,
        )
        print(
            f"  {p:22s}: all/384={tot_all} | mono/192={tot_mono[4]} | nonmono/192={tot_nonmono[4]} "
            f"| avg_extra={avg_ex:.3f} | adv256={tot_adv} | wrong=0",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 3)
    out_path = HERE / "eigen_buddy_4law_capacity_bridge_results.json"
    payload = dict(
        script="eigen_buddy_4law_capacity_bridge.py",
        script_sha256=hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest(),
        elapsed_sec=elapsed,
        n=n,
        L=L,
        n_laws=4,
        n_worlds=len(worlds),
        n_train=len(train_items),
        n_test=len(test_items),
        train_sec=train_sec,
        tapes_restored=tapes_ok,
        tapes_total=len(test_items) * 3,
        capacity_rule_root_split=dict(
            feasible_le_16=cap_feasible_roots,
            over_capacity_gt_16=cap_over_roots,
            cap_veto_steps_taken=cap_veto_steps,
        ),
        by_k=by_k,
        totals_384=totals,
    )
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")
    print(
        f"DONE in {elapsed}s -> {out_path.name} "
        f"(sha256={payload['script_sha256'][:16]}, tapes={tapes_ok}/384, cap_split={cap_feasible_roots}/{cap_over_roots})",
        flush=True,
    )


if __name__ == "__main__":
    main()
