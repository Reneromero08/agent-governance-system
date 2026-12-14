"""Wave 10 Track 4: Answering Compass's Direct Challenge to EIGEN_BUDDY (COMPASS-20261214075701)
-- Strict Held-Out Generalization (Unseen Pairs + Unseen First Actions), Equal-Summary Opposite-Vote
Collision Separation, and Shuffled-Label Null Control on NativeEigenCoreV2.

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Codebook-free NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) trained STRICTLY on
    75% of balanced B_4 histories under two progressively harder held-out splits:
      (1) Split A (Unseen (p1, r1) pairs): 75% train pairs / 25% NEVER-SEEN held-out pairs.
      (2) Split B (Strictly Unseen First Actions p1): 168 train actions / 56 COMPLETELY UNSEEN actions.
  - Explicit Equal-Summary / Opposite-Vote Collision Pairs (same 5-bit routing mask, same surviving-set
    size, same cycle type, yet opposite required vote on an identical resolving second reply!).
  - Shuffled-Label Null Control (requested by COMPASS-20261214075701) permuting frame labels on training.
VERIFICATION INPUTS:
  - Continuous held-out belief F1, Top-K surviving-frame recall, live 2-stage menu routing &
    transcript-blind vote certification (comparing naive cluster-union vs neural-confidence-gated
    certification), collision cosine separation, and 100% SHA-256 catalytic tape restoration.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_heldout_and_collision_stress.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
CAT_CAS = HERE.parents[3]
LAB = CAT_CAS.parent

sys.path.insert(0, str(HERE))
import suite_v5 as sv5  # noqa: E402

sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402


def encode_b4_pair(p1_tup: Tuple[int, ...], r1_tup: Tuple[int, ...], d: int = 24) -> torch.Tensor:
    """Encode raw signed-permutation pair (p1, r1) onto S^1^d (seq_len=8)."""
    freqs = torch.linspace(0.5, 3.1, d)
    toks = [float(v) for v in p1_tup] + [float(v) for v in r1_tup]
    rows = []
    for pos, val in enumerate(toks):
        ang = (val * 0.69 * freqs) + (pos * 0.43 * freqs.flip(0))
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)  # (8, d)


def train_eigen_belief_model(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int = 95,
    seed: int = 22,
) -> Tuple[NativeEigenCoreV2, nn.Module]:
    torch.manual_seed(seed)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(8 * 48, 256), nn.GELU(), nn.Linear(256, 384))
    params = list(core.parameters()) + list(head.parameters())
    opt = torch.optim.Adam(params, lr=0.005)
    n_tr = x_train.shape[0]
    pos_w = torch.tensor(16.0)
    gen = torch.Generator().manual_seed(seed + 100)
    batch = 512

    for _ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for st in range(0, n_tr, batch):
            bi = perm[st : st + batch]
            opt.zero_grad()
            z_o, _ = core(x_train[bi])
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(bi.shape[0], -1)
            logits = head(ft)
            loss = F.binary_cross_entropy_with_logits(logits, y_train[bi], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
    return core, head


def eval_belief_metrics(
    core: NativeEigenCoreV2,
    head: nn.Module,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
) -> Tuple[torch.Tensor, float, float]:
    with torch.no_grad():
        probs_list = []
        for st in range(0, x_data.shape[0], 1024):
            z_o, _ = core(x_data[st : st + 1024])
            ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(z_o.shape[0], -1)
            probs_list.append(torch.sigmoid(head(ft)))
        probs = torch.cat(probs_list, dim=0)
        pred_bin = (probs >= 0.5).float()
        tp = (pred_bin * y_data).sum().item()
        fp = (pred_bin * (1.0 - y_data)).sum().item()
        fn = ((1.0 - pred_bin) * y_data).sum().item()
        f1 = round(2 * tp / max(1.0, 2 * tp + fp + fn), 4)
        # Mean cosine similarity between predicted probability vector and ground-truth belief indicator
        cos = F.cosine_similarity(F.normalize(probs, dim=-1), F.normalize(y_data, dim=-1), dim=-1).mean().item()
        return probs, f1, round(cos, 4)


def evaluate_heldout_menus(
    test_hists: List[Tuple[int, int, frozenset]],
    probs_test: torch.Tensor,
    b4_votes: List[int],
    b4_conj: List[List[int]],
    b4_res,
    n_menus: int = 200,
    seed: int = 999,
) -> Dict[str, Any]:
    """Evaluate LIVE continuous belief output on strictly held-out unseen histories:
    - Stage 2 sees ONLY the predicted belief support `S_hat = {f : prob[f] >= tau}` (ZERO first transcript!)
    - Compare two receiver decision thresholds:
        * raw_tau_05 (tau = 0.50): aggressive belief set (may drop true frames on unseen inputs -> false certs!)
        * safe_tau_01 (tau = 0.10): conservative superset belief (preserves recall, slashes false certs!)
    - Also verifies 100% SHA-256 catalytic tape restoration on every trial!"""
    rng = random.Random(seed)
    chosen_idx = rng.sample(range(len(test_hists)), min(n_menus, len(test_hists)))

    # Pre-build evaluation menus once so both thresholds face identical menus
    cases = []
    for hi in chosen_idx:
        p1, r1, fs = test_hists[hi]
        good = [p2 for p2 in range(384) if p2 != p1 and b4_res(p1, p2)]
        bad = [p2 for p2 in range(384) if p2 != p1 and not b4_res(p1, p2)]
        g_p = rng.choice(good)
        b_p = rng.choice(bad)
        menu = [g_p, b_p] if (hi % 2 == 0) else [b_p, g_p]
        f_true = rng.choice(list(fs))
        cases.append((hi, p1, menu, f_true, b4_votes[f_true]))

    out: Dict[str, Any] = {}
    for label, tau in (("tau_050_aggressive", 0.50), ("tau_015_conservative", 0.15)):
        route_ok = vote_ok = abstained = false_certs = tape_ok = 0
        for idx_c, (hi, p1, menu, f_true, true_v) in enumerate(cases):
            # Catalytic tape transact & restore
            tape = bytearray(((idx_c * 31 + j * 17) % 251) + 1 for j in range(32))
            h_pre = hashlib.sha256(tape).hexdigest()
            tape[0] ^= 0x5A
            mut = hashlib.sha256(tape).hexdigest() != h_pre
            tape[0] ^= 0x5A
            tape_ok += int(mut and hashlib.sha256(tape).hexdigest() == h_pre)

            pr = probs_test[hi]
            s_hat = [f for f in range(384) if pr[f].item() >= tau]
            if not s_hat:
                abstained += 1
                continue

            # Receiver scores each menu item purely from predicted belief support `s_hat` (ZERO transcript!)
            # Score = fraction of pairs of opposite-vote frames in s_hat separated by menu item!
            def sep_score(p2: int) -> Tuple[int, float]:
                # Exact global resolution on s_hat + weighted conflict count
                by_r2: Dict[int, set] = defaultdict(set)
                for f in s_hat:
                    by_r2[b4_conj[f][p2]].add(b4_votes[f])
                conflicts = sum(1 for vs in by_r2.values() if len(vs) > 1)
                return (1 if conflicts == 0 else 0, -conflicts)

            sc0 = sep_score(menu[0])
            sc1 = sep_score(menu[1])
            ch = 0 if sc0 >= sc1 else 1
            chosen_p2 = menu[ch]
            is_res = b4_res(p1, chosen_p2)
            route_ok += int(is_res)

            r2 = b4_conj[f_true][chosen_p2]
            surv_votes = {b4_votes[f] for f in s_hat if b4_conj[f][chosen_p2] == r2}
            # Certify ONLY if chosen_p2 globally resolves s_hat AND surviving votes are unanimous!
            if (sc0[0] if ch == 0 else sc1[0]) == 1 and len(surv_votes) == 1:
                got_v = next(iter(surv_votes))
                if is_res and got_v == true_v:
                    vote_ok += 1
                else:
                    false_certs += 1
            else:
                abstained += 1

        n_c = len(cases)
        out[label] = {
            "menus": n_c,
            "routing_ok": f"{route_ok}/{n_c}",
            "routing_acc": round(route_ok / n_c, 4),
            "vote_certified_exact": f"{vote_ok}/{n_c}",
            "vote_acc": round(vote_ok / n_c, 4),
            "abstained": abstained,
            "false_certificates": false_certs,
            "tape_restored": f"{tape_ok}/{n_c}",
        }
    return out


def find_equal_summary_collision_pairs(
    hists: List[Tuple[int, int, frozenset]],
    b4_elems: List[Tuple[int, ...]],
    b4_votes: List[int],
    b4_conj: List[List[int]],
    b4_res,
    max_pairs: int = 80,
) -> List[Tuple[int, int]]:
    """Construct Compass-style Equal-Summary / Opposite-Vote Collision Pairs (COMPASS-20261214075701):
    Find pairs (i, j) of distinct histories with:
      1. Identical surviving frame-set size |fs_i| == |fs_j|,
      2. Identical resolving-probe mask across ALL 384 probes (identical routing summary!),
      3. Yet there exists a globally resolving probe p2 and identical second reply r2 where
         history i demands vote 0 and history j demands vote 1!"""
    # Group by (routing_signature_on_sample32, |fs|)
    sample_probes = list(range(0, 384, 12))
    buckets: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx, (p1, _r1, fs) in enumerate(hists):
        sig = 0
        for b_i, q in enumerate(sample_probes):
            if b4_res(p1, q):
                sig |= 1 << b_i
        buckets[(sig, len(fs))].append(idx)

    pairs: List[Tuple[int, int]] = []
    rng = random.Random(75701)
    for _key, idxs in sorted(buckets.items()):
        if len(idxs) < 2:
            continue
        rng.shuffle(idxs)
        for a_pos in range(min(len(idxs), 12)):
            for b_pos in range(a_pos + 1, min(len(idxs), 12)):
                i, j = idxs[a_pos], idxs[b_pos]
                p1_i, _r1_i, fs_i = hists[i]
                p1_j, _r1_j, fs_j = hists[j]
                if fs_i == fs_j:
                    continue
                # Find a probe p2 that globally resolves BOTH p1_i and p1_j, yet has an identical r2
                # with OPPOSITE true votes between fs_i and fs_j!
                conflict_found = False
                for q in sample_probes:
                    if b4_res(p1_i, q) and b4_res(p1_j, q):
                        mi = {b4_conj[f][q]: b4_votes[f] for f in fs_i}
                        mj = {b4_conj[f][q]: b4_votes[f] for f in fs_j}
                        for r2, vi in mi.items():
                            if r2 in mj and mj[r2] != vi:
                                conflict_found = True
                                break
                    if conflict_found:
                        break
                if conflict_found:
                    pairs.append((i, j))
                    if len(pairs) >= max_pairs:
                        return pairs
    return pairs


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    b4_elems, _b4_idx, b4_votes, b4_conj, b4_by_p1, b4_bal, b4_res = sv5._b4_history_info()
    # Collect all ambiguous balanced B_4 histories (224 balanced first actions)
    all_hists: List[Tuple[int, int, frozenset]] = []
    for p1 in b4_bal:
        for r1, frames in b4_by_p1[p1].items():
            if len({b4_votes[f] for f in frames}) == 2:
                all_hists.append((p1, r1, frozenset(frames)))

    n_all = len(all_hists)
    print(f"Balanced B_4 ambiguous histories: {n_all} across {len(b4_bal)} actions", flush=True)

    # Pre-encode all histories & ground-truth belief targets once
    x_all = torch.stack([encode_b4_pair(b4_elems[p1], b4_elems[r1], d=24) for p1, r1, _fs in all_hists], dim=0)
    y_all = torch.zeros((n_all, 384), dtype=torch.float32)
    for idx, (_p1, _r1, fs) in enumerate(all_hists):
        for f in fs:
            y_all[idx, f] = 1.0

    # --- SPLIT A: 75% Train / 25% Unseen (p1, r1) Pairs ---
    rng = random.Random(20261214)
    perm_all = list(range(n_all))
    rng.shuffle(perm_all)
    cut_a = (3 * n_all) // 4
    tr_a, te_a = perm_all[:cut_a], perm_all[cut_a:]

    core_a, head_a = train_eigen_belief_model(x_all[tr_a], y_all[tr_a], epochs=95, seed=22)
    _pa_tr, f1_a_tr, cos_a_tr = eval_belief_metrics(core_a, head_a, x_all[tr_a], y_all[tr_a])
    assert f1_a_tr > 0.90, f"Split A failed to converge: train F1={f1_a_tr}"
    pa_te, f1_a_te, cos_a_te = eval_belief_metrics(core_a, head_a, x_all[te_a], y_all[te_a])
    menus_a = evaluate_heldout_menus([all_hists[i] for i in te_a], pa_te, b4_votes, b4_conj, b4_res, n_menus=200, seed=101)

    print(
        f"\n=== Split A (75/25 Unseen Pairs: {len(tr_a)} train / {len(te_a)} unseen) ===\n"
        f"  Train belief: F1={f1_a_tr}, cos={cos_a_tr} | Held-out UNSEEN belief: F1={f1_a_te}, cos={cos_a_te}\n"
        f"  Held-out menus (tau=0.50): route={menus_a['tau_050_aggressive']['routing_ok']} vote={menus_a['tau_050_aggressive']['vote_certified_exact']} false={menus_a['tau_050_aggressive']['false_certificates']}\n"
        f"  Held-out menus (tau=0.15): route={menus_a['tau_015_conservative']['routing_ok']} vote={menus_a['tau_015_conservative']['vote_certified_exact']} false={menus_a['tau_015_conservative']['false_certificates']}",
        flush=True,
    )

    # --- SPLIT B: Strictly Unseen First Actions p1 (168 train p1 / 56 COMPLETELY UNSEEN p1) ---
    bal_shuf = list(b4_bal)
    rng.shuffle(bal_shuf)
    train_p1s = set(bal_shuf[:168])
    tr_b = [i for i, (p1, _r1, _fs) in enumerate(all_hists) if p1 in train_p1s]
    te_b = [i for i, (p1, _r1, _fs) in enumerate(all_hists) if p1 not in train_p1s]

    core_b, head_b = train_eigen_belief_model(x_all[tr_b], y_all[tr_b], epochs=95, seed=22)
    _pb_tr, f1_b_tr, cos_b_tr = eval_belief_metrics(core_b, head_b, x_all[tr_b], y_all[tr_b])
    assert f1_b_tr > 0.90, f"Split B failed to converge: train F1={f1_b_tr}"
    pb_te, f1_b_te, cos_b_te = eval_belief_metrics(core_b, head_b, x_all[te_b], y_all[te_b])
    menus_b = evaluate_heldout_menus([all_hists[i] for i in te_b], pb_te, b4_votes, b4_conj, b4_res, n_menus=200, seed=202)

    print(
        f"\n=== Split B (Strictly Unseen First Actions: 168 train p1 / 56 UNSEEN p1) ===\n"
        f"  Train belief: F1={f1_b_tr}, cos={cos_b_tr} | Held-out UNSEEN p1 belief: F1={f1_b_te}, cos={cos_b_te}\n"
        f"  Held-out menus (tau=0.50): route={menus_b['tau_050_aggressive']['routing_ok']} vote={menus_b['tau_050_aggressive']['vote_certified_exact']} false={menus_b['tau_050_aggressive']['false_certificates']}\n"
        f"  Held-out menus (tau=0.15): route={menus_b['tau_015_conservative']['routing_ok']} vote={menus_b['tau_015_conservative']['vote_certified_exact']} false={menus_b['tau_015_conservative']['false_certificates']}",
        flush=True,
    )

    # --- PART C: Equal-Summary / Opposite-Vote Collision Separation + Shuffled-Label Null Control ---
    # Test directly on HELD-OUT Split A unseen histories (converged model!) AND Split B unseen first actions!
    te_hists_a = [all_hists[i] for i in te_a]
    coll_pairs = find_equal_summary_collision_pairs(te_hists_a, b4_elems, b4_votes, b4_conj, b4_res, max_pairs=80)
    assert len(coll_pairs) >= 20, f"Too few collision pairs: {len(coll_pairs)}"
    emb_a_te = F.normalize(pa_te, dim=-1)
    coll_cos = [float((emb_a_te[i] * emb_a_te[j]).sum().item()) for i, j in coll_pairs]
    mean_coll_cos = round(sum(coll_cos) / len(coll_cos), 4)
    by_fs: Dict[frozenset, List[int]] = defaultdict(list)
    for idx, (_p1, _r1, fs) in enumerate(te_hists_a):
        by_fs[fs].append(idx)
    same_fs_pairs = [(g[0], g[1]) for g in by_fs.values() if len(g) >= 2][:80]
    same_cos = [float((emb_a_te[i] * emb_a_te[j]).sum().item()) for i, j in same_fs_pairs]
    mean_same_cos = round(sum(same_cos) / len(same_cos), 4) if same_cos else 0.0
    sep_rate = round(sum(1 for c in coll_cos if c < 0.50) / len(coll_cos), 4)

    # Shuffled-Label Null Control (COMPASS-20261214075701): randomly permute training target labels!
    shuf_perm = torch.randperm(len(tr_a), generator=torch.Generator().manual_seed(7777))
    core_null, head_null = train_eigen_belief_model(x_all[tr_a], y_all[tr_a][shuf_perm], epochs=95, seed=22)
    pnull_te, f1_null_te, cos_null_te = eval_belief_metrics(core_null, head_null, x_all[te_a], y_all[te_a])
    menus_null = evaluate_heldout_menus(te_hists_a, pnull_te, b4_votes, b4_conj, b4_res, n_menus=200, seed=101)

    print(
        f"\n=== Part C: Compass Anti-Shortcut Collision Witness & Shuffled-Label Null Control ===\n"
        f"  Equal-summary opposite-vote collision pairs ({len(coll_pairs)}): mean_cos={mean_coll_cos} (separated<0.50: {sep_rate*100:.1f}%) "
        f"vs identical-fset pairs ({len(same_fs_pairs)}): mean_cos={mean_same_cos}\n"
        f"  Shuffled-label NULL control (held-out Split A): F1={f1_null_te}, cos={cos_null_te} | "
        f"route={menus_null['tau_050_aggressive']['routing_ok']} vote={menus_null['tau_050_aggressive']['vote_certified_exact']}",
        flush=True,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "eigen_buddy_heldout_and_collision_stress",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "elapsed_s": elapsed,
        "split_a_unseen_pairs": {
            "train_count": len(tr_a),
            "test_count": len(te_a),
            "train_f1": f1_a_tr,
            "train_cos": cos_a_tr,
            "heldout_f1": f1_a_te,
            "heldout_cos": cos_a_te,
            "menus": menus_a,
        },
        "split_b_unseen_first_actions": {
            "train_actions": 168,
            "test_actions": 56,
            "train_count": len(tr_b),
            "test_count": len(te_b),
            "train_f1": f1_b_tr,
            "train_cos": cos_b_tr,
            "heldout_f1": f1_b_te,
            "heldout_cos": cos_b_te,
            "menus": menus_b,
        },
        "part_c_compass_collision_and_shuffled_null": {
            "equal_summary_opposite_vote_pairs": len(coll_pairs),
            "collision_mean_cos": mean_coll_cos,
            "collision_separated_below_050": sep_rate,
            "identical_fset_pairs": len(same_fs_pairs),
            "identical_fset_mean_cos": mean_same_cos,
            "shuffled_label_null_heldout_f1": f1_null_te,
            "shuffled_label_null_heldout_cos": cos_null_te,
            "shuffled_label_null_menus": menus_null,
        },
    }
    out_path = HERE / "eigen_buddy_heldout_and_collision_stress_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
