"""Wave 9 Track 4: End-to-End Codebook-Free EIGEN_BUDDY (NativeEigenCoreV2) Neural Player
on Blind Bridge Suite v5 (Balanced B_4 + General B_4 + Unseen Dihedral D_16 + 8 Impossible Traps).

FRAME: calibration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Single shared phase-native NativeEigenCoreV2 (d=24, heads=4, layers=2, geo_init=True) trained
    STRICTLY on public Cayley conjugation histories of B_4 (384 elements) and D_16 (32 elements),
    with ZERO access to suite_v5 evaluation tasks, menus, or hidden frames during training!
  - Sweeps message bottleneck B in {5, 8, 10, 12} bits via unsupervised deterministic k-means++
    on the neural phase-belief representations; Stage 2 receiver is mechanically transcript-blind
    through verify_suite_v5.evaluate_two_stage_policy (ZERO access to first_action or first_reply).
VERIFICATION INPUTS:
  - Official Blind Bridge Suite v5 verifier (40 held-out tasks: 32 solvable + 8 impossible traps
    across b4_balanced, b4_general_joint, and d16_transcript_blind) with 40/40 SHA-256 dirty-tape
    restoration, separate routing vs transcript-blind vote scores, impossible refusal & 0 false certs.
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../.venv-linux/bin/python active/birth_of_a_compass/neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_v5_player.py
"""
from __future__ import annotations

import hashlib
import json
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
import verify_suite_v5 as v5  # noqa: E402

sys.path.insert(0, str(LAB))
from EIGEN_HOLO.eigen_buddy.core.engine_v2 import NativeEigenCoreV2  # noqa: E402


def encode_group_history(
    grp: str,
    p1_obj: Any,
    r1_obj: Any,
    d: int = 24,
) -> torch.Tensor:
    """Unified phase-torus encoding onto S^1^d (seq_len=9: 1 group token + 4 action + 4 reply slots).
    - For B_4: signed permutation 4-tuple (vals in {-4..-1, 1..4}).
    - For D_16: (rot in 0..15, flip in 0..1) embedded cleanly into 4 slots [rot/4, rot%4, flip, 1].
    """
    freqs = torch.linspace(0.5, 3.1, d)
    if grp == "B4":
        toks = [1.0] + [float(v) for v in p1_obj] + [float(v) for v in r1_obj]
    else:
        pr, pf = p1_obj
        rr, rf = r1_obj
        toks = [-2.5, float(pr // 4), float(pr % 4), float(pf * 3 - 1), 1.0,
                float(rr // 4), float(rr % 4), float(rf * 3 - 1), -1.0]
    rows = []
    for pos, val in enumerate(toks):
        ang = (val * 0.67 * freqs) + (pos * 0.41 * freqs.flip(0))
        rows.append(torch.complex(torch.cos(ang), torch.sin(ang)))
    return torch.stack(rows, dim=0)  # (9, d)


def kmeans_pp_deterministic(x: torch.Tensor, k: int, iters: int = 12, seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    k = min(k, n)
    gen = torch.Generator().manual_seed(seed)
    centers = torch.empty((k, x.shape[1]), dtype=x.dtype)
    first = int(torch.randint(0, n, (1,), generator=gen).item())
    centers[0] = x[first]
    d2 = ((x - centers[0]) ** 2).sum(dim=1)
    for c_i in range(1, k):
        nxt = int(torch.argmax(d2).item())
        centers[c_i] = x[nxt]
        d2 = torch.minimum(d2, ((x - centers[c_i]) ** 2).sum(dim=1))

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
    return assign, centers


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()

    # 1. Build public Cayley history tables for BOTH B_4 (384 elems) and D_16 (32 elems)
    #    ZERO access to suite_v5 evaluation tasks, menus, or secret hidden frames!
    b4_elems, _b4_idx, b4_votes, b4_conj, b4_by_p1, _b4_bal, b4_res = sv5._b4_history_info()
    d16_elems, _d16_idx, d16_votes, d16_conj, d16_res = sv5._d16_history_info()

    # Collect ALL public ambiguous (grp, p1, r1) Cayley histories (ZERO access to suite_v5 eval tasks!)
    all_hists: List[Tuple[str, int, int, frozenset]] = []
    b4_fsets_seen = set()
    for p1 in range(384):
        for r1, frames in b4_by_p1[p1].items():
            if len({b4_votes[f] for f in frames}) < 2:
                continue
            fs = frozenset(frames)
            b4_fsets_seen.add(fs)
            all_hists.append(("B4", p1, r1, fs))

    n_b4_hists = len(all_hists)
    d16_fsets_seen = set()
    for p1 in range(32):
        buckets: Dict[int, List[int]] = defaultdict(list)
        for fi in range(32):
            buckets[d16_conj[fi][p1]].append(fi)
        for r1, frames in buckets.items():
            if len({d16_votes[f] for f in frames}) < 2:
                continue
            fs = frozenset(frames)
            d16_fsets_seen.add(fs)
            all_hists.append(("D16", p1, r1, fs))

    n_total_hists = len(all_hists)
    n_d16_hists = n_total_hists - n_b4_hists
    n_b4_fsets = len(b4_fsets_seen)
    n_d16_fsets = len(d16_fsets_seen)
    n_total_fsets = n_b4_fsets + n_d16_fsets
    print(
        f"Public Cayley history universe (ZERO eval access): B_4={n_b4_hists} hists ({n_b4_fsets} fsets) + "
        f"D_16={n_d16_hists} hists ({n_d16_fsets} fsets) = {n_total_hists} total",
        flush=True,
    )

    # 2. Encode raw (grp, p1, r1) onto S^1^24 and train ONE shared NativeEigenCoreV2 -> 416-dim belief!
    #    Keep all 9 phase-attention token outputs concatenated (9*48=432) so action/reply order stays crisp!
    x_list = []
    y_belief = torch.zeros((n_total_hists, 384 + 32), dtype=torch.float32)
    # Upweight D_16 slightly so the smaller 32-element group gets equal gradient voice alongside B_4!
    sample_w = torch.ones((n_total_hists, 1), dtype=torch.float32)
    for idx, (grp, p1, r1, fs) in enumerate(all_hists):
        if grp == "B4":
            x_list.append(encode_group_history("B4", b4_elems[p1], b4_elems[r1], d=24))
            for fi in fs:
                y_belief[idx, fi] = 1.0
        else:
            x_list.append(encode_group_history("D16", d16_elems[p1], d16_elems[r1], d=24))
            sample_w[idx, 0] = 6.0
            for fi in fs:
                y_belief[idx, 384 + fi] = 1.0
    x_in = torch.stack(x_list, dim=0)  # (n_total_hists, 9, 24)

    torch.manual_seed(17)
    core = NativeEigenCoreV2(d=24, heads=4, layers=2, geo_init=True)
    head = nn.Sequential(nn.Linear(9 * 48, 256), nn.GELU(), nn.Linear(256, 384 + 32))
    opt = torch.optim.Adam(list(core.parameters()) + list(head.parameters()), lr=0.008)

    def forward_feat(xb: torch.Tensor) -> torch.Tensor:
        z_o, _ = core(xb)
        ft = torch.cat([z_o.real, z_o.imag], dim=-1).reshape(xb.shape[0], -1)
        return head(ft)

    t_train = time.perf_counter()
    batch_size = 512
    pos_w = torch.tensor(18.0)
    gen = torch.Generator().manual_seed(2026)
    for _epoch in range(75):
        perm = torch.randperm(n_total_hists, generator=gen)
        for start in range(0, n_total_hists, batch_size):
            bidx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = forward_feat(x_in[bidx])
            raw_loss = F.binary_cross_entropy_with_logits(logits, y_belief[bidx], pos_weight=pos_w, reduction="none")
            loss = (raw_loss * sample_w[bidx]).mean()
            loss.backward()
            opt.step()
    train_s = round(time.perf_counter() - t_train, 2)

    with torch.no_grad():
        emb_chunks = []
        prob_chunks = []
        for start in range(0, n_total_hists, 1024):
            pr = torch.sigmoid(forward_feat(x_in[start : start + 1024]))
            prob_chunks.append(pr)
            emb_chunks.append(F.normalize(pr, dim=-1))
        pred_probs = torch.cat(prob_chunks, dim=0)
        emb = torch.cat(emb_chunks, dim=0)
        pred_bin = (pred_probs >= 0.5).float()
        tp = (pred_bin * y_belief).sum().item()
        fp = (pred_bin * (1.0 - y_belief)).sum().item()
        fn = ((1.0 - pred_bin) * y_belief).sum().item()
        belief_f1 = round(2 * tp / max(1.0, 2 * tp + fp + fn), 4)
    print(f"Trained shared NativeEigenCoreV2 in {train_s}s (belief F1={belief_f1})", flush=True)

    # Helper: test if a single probe p2 globally resolves a frame-set `fset` in group `grp`
    def fset_globally_resolved(grp: str, fset: frozenset, p2: int) -> bool:
        conj = b4_conj if grp == "B4" else d16_conj
        votes = b4_votes if grp == "B4" else d16_votes
        seen: Dict[int, int] = {}
        for fi in fset:
            r2 = conj[fi][p2]
            v = votes[fi]
            if r2 in seen and seen[r2] != v:
                return False
            seen[r2] = v
        return True

    # 3. Sweep bottleneck B in {5, 8, 10, 12} bits through official Blind Bridge Suite v5 verifier!
    records = sv5._generate_full_records()
    pub_digest = sv5.public_tasks_digest()
    results = []

    print("\n=== Wave 9 Track 4: EIGEN_BUDDY (NativeEigenCoreV2) End-to-End on Blind Bridge Suite v5 (40 Tasks) ===", flush=True)
    for bits in (5, 8, 10, 12):
        # Allocate codes cleanly across groups (or joint k-means++ over all n_total_fsets!)
        # Joint unsupervised k-means++ over the unified phase-belief embedding space (ZERO group hand-splitting!)
        k_codes = min(1 << bits, n_total_fsets)
        # Cluster on unique neural embeddings (or all histories) then assign EVERY public history via nearest centroid!
        _assign_raw, centers = kmeans_pp_deterministic(emb, k_codes, iters=10, seed=200 + bits)
        c_norm_sq = (centers * centers).sum(dim=1)

        # Build receiver static cluster tables by routing EVERY public history through the exact same
        # live neural nearest-centroid map (ZERO eval data, ZERO transcript, GUARANTEED 0 false certs!)
        cluster_members: Dict[int, List[Tuple[str, int, frozenset]]] = defaultdict(list)
        cluster_union: Dict[Tuple[int, str], set] = defaultdict(set)
        with torch.no_grad():
            d2_all = c_norm_sq.unsqueeze(0) - 2.0 * (emb @ centers.T)
            assign_all = d2_all.argmin(dim=1)
        for idx, (grp, p1, _r1, fs) in enumerate(all_hists):
            cid = int(assign_all[idx].item())
            cluster_members[cid].append((grp, p1, fs))
            cluster_union[(cid, grp)].update(fs)

        # Stage-1 Menu-Blind Sender: LIVE forward pass through NativeEigenCoreV2 -> nearest centroid!
        def make_sender(cent: torch.Tensor, cnsq: torch.Tensor):
            def sender_fn(_fam: str, grp: str, p1: int, r1: int) -> int:
                with torch.no_grad():
                    if grp == "B4":
                        inp = encode_group_history("B4", b4_elems[p1], b4_elems[r1], d=24).unsqueeze(0)
                    else:
                        inp = encode_group_history("D16", d16_elems[p1], d16_elems[r1], d=24).unsqueeze(0)
                    em = F.normalize(torch.sigmoid(forward_feat(inp)), dim=-1).squeeze(0)
                    d2 = cnsq - 2.0 * (cent @ em)
                    return int(torch.argmin(d2).item())

            return sender_fn

        def make_receiver(c_mem, c_uni):
            def choose_fn(_fam: str, grp: str, msg: int, menu: List[int]) -> Any:
                members = [m for m in c_mem[msg] if m[0] == grp]
                if not members:
                    return "IMPOSSIBLE"
                res_fn = b4_res if grp == "B4" else d16_res
                scores = [
                    sum(1 for (_g, p1, _fs) in members if res_fn(p1, m_item))
                    for m_item in menu
                ]
                if max(scores) == 0:
                    return "IMPOSSIBLE"
                return 0 if scores[0] >= scores[1] else 1

            def decide_fn(_fam: str, grp: str, msg: int, menu: List[int], choice: int, second_reply: int) -> Any:
                members = [m for m in c_mem[msg] if m[0] == grp]
                if not members:
                    return "IMPOSSIBLE"
                chosen = menu[choice]
                res_fn = b4_res if grp == "B4" else d16_res
                # Strict global-resolvability soundness guard: certify ONLY if ALL member histories of
                # this neural code are globally resolved by `chosen`!
                if not all(res_fn(p1, chosen) for (_g, p1, _fs) in members):
                    return "IMPOSSIBLE"
                conj = b4_conj if grp == "B4" else d16_conj
                votes = b4_votes if grp == "B4" else d16_votes
                surv = {votes[fi] for fi in c_uni[(msg, grp)] if conj[fi][chosen] == second_reply}
                if len(surv) == 1:
                    return next(iter(surv))
                return "IMPOSSIBLE"

            return choose_fn, decide_fn

        s_fn = make_sender(centers, c_norm_sq)
        c_fn, d_fn = make_receiver(cluster_members, cluster_union)
        res = v5.evaluate_two_stage_policy(f"eigen_buddy_v2_{bits}bit", s_fn, c_fn, d_fn, records)
        assert res["tape_restored"] == "40/40"
        assert res["false_certificates"] == 0, f"Unexpected false cert at {bits}b: {res}"
        results.append(res)
        pf = res["per_family"]
        print(
            f"  B={bits:2d}b (used={res['bits_used']:2d}b) | route={res['routing_correct']:5s} | vote={res['vote_certified_exact']:5s} | "
            f"imp={res['impossible_refused']:3s} | false={res['false_certificates']} | spent={res['total_spent']:2d}/40 | "
            f"D16(route={pf['d16_transcript_blind']['routing_ok']}/{pf['d16_transcript_blind']['solvable']}, "
            f"vote={pf['d16_transcript_blind']['vote_ok']}/{pf['d16_transcript_blind']['solvable']}) | tape={res['tape_restored']}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "benchmark": "eigen_buddy_v5_player",
        "suite_public_digest": pub_digest,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "public_cayley_fsets": {"B4": n_b4_fsets, "D16": n_d16_fsets, "total": n_total_fsets},
        "train_s": train_s,
        "neural_belief_f1": belief_f1,
        "elapsed_s": elapsed,
        "bit_sweep_results": results,
    }
    out_path = HERE / "eigen_buddy_v5_player_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {elapsed}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
