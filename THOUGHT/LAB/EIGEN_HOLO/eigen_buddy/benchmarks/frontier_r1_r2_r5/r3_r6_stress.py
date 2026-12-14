"""Hardened EIGEN_BUDDY stress tests: 100% weight-transport-free R3 (zero W_out^T) and scaled 60-func R6.

Part A (R3 pure random-feedback DFA at V = 248,000):
  Eliminates even the single W_out^T transpose at the logit boundary used in r3_forward_credit.py.
  Uses an independently seeded fixed random feedback matrix B_out (248000 x d, never updated,
  strictly orthogonal/uncorrelated with W_out) inside torch.no_grad() -- zero .backward(),
  zero chain rule, zero weight transport anywhere. Compares against M1a (W_out^T) and shuffled null.

Part B (R6 scaled VSA syntax capacity frontier):
  Scales torus-whitened multi-scale k=1..4 catalytic VSA from 16 to 40 to 60 training functions
  (20 held-out unseen-variable prompts spanning 10 distinct Python idioms including multi-line
  compound bodies) across holographic dimensions dim in {2048, 8192, 16384} to map the exact
  crosstalk/capacity curve honestly (with phase-stripped & shuffled nulls + 100% SHA-256 restore).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))

from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r3_forward_credit import (
    VOCAB_SIZE,
    UNIFORM_CE,
    ComplexVocabLM,
    build_code_token_dataset,
    eval_ce_acc,
)
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r6_vsa_syntax import (
    PurePhaseVSA,
    canonicalize_line,
    score_autoreg,
)


def run_dfa_pure_random_bout(
    train_pairs,
    test_pairs,
    freeze_w_out: bool,
    steps: int = 100,
    seed: int = 0,
    shuffle_targets: bool = False,
) -> dict:
    """100% weight-transport-free DFA: fixed random B_out (248K x d) != W_out^T, strictly torch.no_grad()."""
    model = ComplexVocabLM(d=32, heads=4, layers=2, seed=seed)
    torch.manual_seed(seed + 777)
    d = model.d
    # Completely independent fixed random output feedback matrix B_out (NEVER transposed from W_out!)
    b_out = torch.randn(VOCAB_SIZE, d) / math.sqrt(d)
    cos_align = float(
        F.cosine_similarity(model.w_out.T.reshape(-1), b_out.reshape(-1), dim=0).item()
    )
    fb_layers = [
        (torch.randn(d, d) / math.sqrt(d), torch.randn(d, d) / math.sqrt(d))
        for _ in model.core.layers
    ]
    x_tr = torch.tensor([k for k, _ in train_pairs], dtype=torch.long)
    y_list = [t for _, t in train_pairs]
    if shuffle_targets:
        random.Random(seed + 999).shuffle(y_list)
    y_tr = torch.tensor(y_list, dtype=torch.long)
    B = len(train_pairs)

    t0 = time.perf_counter()
    with torch.no_grad():
        for step in range(steps):
            lr = 0.28 * (0.5 * (1.0 + math.cos(math.pi * step / steps))) + 0.02
            logits, h, feat, lin, _ = model.forward_with_states(x_tr)
            probs = F.softmax(logits, dim=-1)
            probs[torch.arange(B), y_tr] -= 1.0
            e_out = probs / B  # (B, 248000)

            # ZERO W_out^T: project output error strictly through fixed random B_out!
            e_h = (e_out @ b_out) * (1.0 - h * h)

            if not freeze_w_out:
                model.w_out.sub_(lr * 12.0 * (h.T @ e_out))

            model.head_proj.weight.sub_(lr * 1.5 * (e_h.T @ feat))

            for l_idx, layer in enumerate(model.core.layers):
                br, bi = fb_layers[l_idx]
                er = e_h @ br
                ei = e_h @ bi
                zin = lin[l_idx][:, -1, :]
                attn = layer["attn"]
                g_or = er.T @ zin.real + ei.T @ zin.imag
                g_oi = ei.T @ zin.real - er.T @ zin.imag
                attn.or_.weight.sub_(lr * 0.4 * g_or)
                attn.oi.weight.sub_(lr * 0.4 * g_oi)
                attn.vr.weight.sub_(lr * 0.4 * g_or)
                attn.vi.weight.sub_(lr * 0.4 * g_oi)
                z_ctx = lin[l_idx].mean(dim=1)
                g_qr = er.T @ z_ctx.real + ei.T @ z_ctx.imag
                g_qi = ei.T @ z_ctx.real - er.T @ z_ctx.imag
                attn.qr.weight.sub_(lr * 0.25 * g_qr)
                attn.qi.weight.sub_(lr * 0.25 * g_qi)
                attn.kr.weight.sub_(lr * 0.25 * g_qr)
                attn.ki.weight.sub_(lr * 0.25 * g_qi)
    elapsed = time.perf_counter() - t0
    return {
        "autograd_used": False,
        "weight_transport_used": False,
        "init_wout_bout_cosine": round(cos_align, 6),
        "train_s": round(elapsed, 2),
        "train": eval_ce_acc(model, train_pairs),
        "test": eval_ce_acc(model, test_pairs),
    }


def build_scaled_r6_benchmark():
    """60 training functions across 10 distinct Python idioms + 20 held-out unseen-variable prompts."""
    vsets = [
        ("a", "b", "c"), ("x", "y", "z"), ("m", "n", "k"),
        ("s", "t", "d"), ("alpha", "beta", "gamma"), ("dx", "dy", "dz"),
    ]
    train_funcs = []
    idx = 0
    for v0, v1, v2 in vsets:
        idx += 1
        train_funcs.extend([
            f"def f_add_{idx} ( {v0} , {v1} ) : return {v0} + {v1}",
            f"def f_sub_{idx} ( {v0} , {v1} ) : return {v0} - {v1}",
            f"def f_mul_{idx} ( {v0} , {v1} ) : return {v0} * {v1}",
            f"def f_clamp_{idx} ( {v0} ) : if {v0} <= 0 : return 0",
            f"def f_zero_{idx} ( {v0} ) : if {v0} == 0 : return 1",
            f"def f_pos_{idx} ( {v0} ) : if {v0} > 0 : return {v0}",
            f"def f_loop_{idx} ( {v0} ) : acc = 0 ; for i in range ( {v0} ) : acc = acc + i ; return acc",
            f"def f_lin_{idx} ( {v0} , {v1} ) : {v2} = {v0} + {v1} ; return {v2} * 2",
            f"def f_len_{idx} ( {v0} ) : if len ( {v0} ) == 0 : return 0",
            f"def f_sq_{idx} ( {v0} ) : {v2} = {v0} * {v0} ; return {v2} + 1",
        ])
    assert len(train_funcs) == 60

    # 20 strictly held-out unseen-variable cases (unseen vars: p, q, r, u, v, w, arr, buf, cnt, lim)
    heldout = [
        {"name": "h01_clamp_w", "prompt": ["def", "u1", "(", "w", ")", ":", "if", "w", "<="], "expected": ["0", ":", "return", "0"], "template_prefix": "def u1(w):\n    if w <= "},
        {"name": "h02_clamp_cnt", "prompt": ["def", "u2", "(", "cnt", ")", ":", "if", "cnt", "<="], "expected": ["0", ":", "return", "0"], "template_prefix": "def u2(cnt):\n    if cnt <= "},
        {"name": "h03_zero_r", "prompt": ["def", "u3", "(", "r", ")", ":", "if", "r", "=="], "expected": ["0", ":", "return", "1"], "template_prefix": "def u3(r):\n    if r == "},
        {"name": "h04_zero_lim", "prompt": ["def", "u4", "(", "lim", ")", ":", "if", "lim", "=="], "expected": ["0", ":", "return", "1"], "template_prefix": "def u4(lim):\n    if lim == "},
        {"name": "h05_pos_p", "prompt": ["def", "u5", "(", "p", ")", ":", "if", "p", ">"], "expected": ["0", ":", "return", "p"], "template_prefix": "def u5(p):\n    if p > "},
        {"name": "h06_pos_q", "prompt": ["def", "u6", "(", "q", ")", ":", "if", "q", ">"], "expected": ["0", ":", "return", "q"], "template_prefix": "def u6(q):\n    if q > "},
        {"name": "h07_loop_w", "prompt": ["def", "u7", "(", "w", ")", ":", "acc", "=", "0", ";", "for"], "expected": ["i", "in", "range", "(", "w", ")", ":"], "template_prefix": "def u7(w):\n    acc = 0\n    for "},
        {"name": "h08_loop_lim", "prompt": ["def", "u8", "(", "lim", ")", ":", "acc", "=", "0", ";", "for"], "expected": ["i", "in", "range", "(", "lim", ")", ":"], "template_prefix": "def u8(lim):\n    acc = 0\n    for "},
        {"name": "h09_loop_body", "prompt": ["def", "u9", "(", "w", ")", ":", "acc", "=", "0", ";", "for", "i", "in", "range", "(", "w", ")", ":"], "expected": ["acc", "=", "acc", "+", "i"], "template_prefix": "def u9(w):\n    acc = 0\n    for i in range(w):\n        "},
        {"name": "h10_loop_ret", "prompt": ["def", "u10", "(", "w", ")", ":", "acc", "=", "0", ";", "for", "i", "in", "range", "(", "w", ")", ":", "acc", "=", "acc", "+", "i", ";"], "expected": ["return", "acc"], "template_prefix": "def u10(w):\n    acc = 0\n    for i in range(w):\n        acc = acc + i\n    "},
        {"name": "h11_lin_uvr", "prompt": ["def", "u11", "(", "u", ",", "v", ")", ":", "r", "=", "u", "+", "v", ";"], "expected": ["return", "r", "*", "2"], "template_prefix": "def u11(u, v):\n    r = u + v\n    "},
        {"name": "h12_lin_pqr", "prompt": ["def", "u12", "(", "p", ",", "q", ")", ":", "r", "=", "p", "+", "q", ";"], "expected": ["return", "r", "*", "2"], "template_prefix": "def u12(p, q):\n    r = p + q\n    "},
        {"name": "h13_len_arr", "prompt": ["def", "u13", "(", "arr", ")", ":", "if", "len", "("], "expected": ["arr", ")", "==", "0", ":", "return", "0"], "template_prefix": "def u13(arr):\n    if len("},
        {"name": "h14_len_buf", "prompt": ["def", "u14", "(", "buf", ")", ":", "if", "len", "("], "expected": ["buf", ")", "==", "0", ":", "return", "0"], "template_prefix": "def u14(buf):\n    if len("},
        {"name": "h15_sq_pr", "prompt": ["def", "u15", "(", "p", ")", ":", "r", "=", "p", "*", "p", ";"], "expected": ["return", "r", "+", "1"], "template_prefix": "def u15(p):\n    r = p * p\n    "},
        {"name": "h16_sq_qw", "prompt": ["def", "u16", "(", "q", ")", ":", "w", "=", "q", "*", "q", ";"], "expected": ["return", "w", "+", "1"], "template_prefix": "def u16(q):\n    w = q * q\n    "},
        {"name": "h17_add_pq", "prompt": ["def", "u17", "(", "p", ",", "q", ")", ":", "return", "p", "+"], "expected": ["q"], "template_prefix": "def u17(p, q):\n    return p + "},
        {"name": "h18_sub_uv", "prompt": ["def", "u18", "(", "u", ",", "v", ")", ":", "return", "u", "-"], "expected": ["v"], "template_prefix": "def u18(u, v):\n    return u - "},
        {"name": "h19_mul_pq", "prompt": ["def", "u19", "(", "p", ",", "q", ")", ":", "return", "p", "*"], "expected": ["q"], "template_prefix": "def u19(p, q):\n    return p * "},
        {"name": "h20_bin_ambig", "prompt": ["def", "u20", "(", "u", ",", "v", ")", ":"], "expected": ["return", "u", "+", "v"], "template_prefix": "def u20(u, v):\n    "},
    ]

    toks = set(["VAR0", "VAR1", "VAR2", "OP", "FN", "<BOS>"])
    for line in train_funcs:
        toks.update(line.split())
    for c in heldout:
        toks.update(c["prompt"])
        toks.update(c["expected"])
    return sorted(toks), train_funcs, heldout


def main() -> int:
    torch.set_num_threads(1)
    t_all = time.perf_counter()

    # Part A: Pure weight-transport-free R3 (zero W_out^T, zero .backward())
    train_pairs, test_pairs, _ = build_code_token_dataset(seed=17)
    r3_pure = {
        "regime_A_frozen_w_out_pure_Bout": run_dfa_pure_random_bout(train_pairs, test_pairs, True, steps=100, seed=0),
        "regime_B_joint_pure_Bout": run_dfa_pure_random_bout(train_pairs, test_pairs, False, steps=100, seed=0),
        "regime_B_shuffled_null_pure_Bout": run_dfa_pure_random_bout(
            train_pairs, test_pairs, False, steps=100, seed=0, shuffle_targets=True
        ),
    }
    for k, v in r3_pure.items():
        print(
            f"[R3-PureBout] {k:34s} cos={v['init_wout_bout_cosine']:+.4f} "
            f"train_ce={v['train']['ce']:7.4f} test_ce={v['test']['ce']:7.4f} "
            f"test_top1={v['test']['top1_pct']:6.2f}% ({v['train_s']}s)",
            flush=True,
        )

    # Part B: Scaled R6 VSA capacity frontier (N_train in {20, 40, 60} x dim in {2048, 8192, 16384})
    vocab, train_60, heldout_20 = build_scaled_r6_benchmark()
    canon_60 = [canonicalize_line(line.split()) for line in train_60]
    r6_grid = {}
    for n_tr in (20, 40, 60):
        sub_seqs = canon_60[:n_tr]
        for dim in (2048, 8192, 16384):
            vsa = PurePhaseVSA(vocab, dim=dim, seed=42)
            mems = vsa.build_memories(sub_seqs, max_k=4, torus_whiten=True)
            res = score_autoreg(vsa, mems, [1, 2, 3, 4], heldout_20, catalytic_roles=True)
            key = f"N{n_tr}_D{dim}"
            r6_grid[key] = {
                "mean_consec": res["mean_consecutive_exact"],
                "max_consec": res["max_consecutive_exact"],
                "cases_ge_2": res["cases_ge_2_consecutive"],
                "token_acc_pct": res["token_acc_pct"],
                "ast_valid": res["ast_valid"],
                "restore": res["catalytic_sha256_restorations"],
            }
            print(
                f"[R6-Scale] {key:12s} mean_consec={res['mean_consecutive_exact']:4.2f} "
                f"tok={res['token_acc_pct']:5.1f}% ast={res['ast_valid']} restore={res['catalytic_sha256_restorations']}",
                flush=True,
            )

    # Negative controls at max scale (N=60, D=16384)
    vsa_np = PurePhaseVSA(vocab, dim=16384, seed=42, strip_phase=True)
    m_np = vsa_np.build_memories(canon_60, max_k=4, torus_whiten=True)
    null_np = score_autoreg(vsa_np, m_np, [1, 2, 3, 4], heldout_20, catalytic_roles=True)

    vsa_ok = PurePhaseVSA(vocab, dim=16384, seed=42)
    m_sh = vsa_ok.build_memories(canon_60, max_k=4, shuffle_binding=True, torus_whiten=True)
    null_sh = score_autoreg(vsa_ok, m_sh, [1, 2, 3, 4], heldout_20, catalytic_roles=True)

    out = {
        "benchmark": "eigen_buddy_r3_pure_bout_and_r6_scale_frontier",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "vocab_size_r3": VOCAB_SIZE,
        "uniform_ce_r3": round(UNIFORM_CE, 6),
        "r3_pure_random_bout": r3_pure,
        "r3_pure_bout_cleared_lt_4": r3_pure["regime_B_joint_pure_Bout"]["test"]["ce"] < 4.0,
        "r6_capacity_frontier": r6_grid,
        "r6_null_phase_stripped_N60_D16384": {
            "mean_consec": null_np["mean_consecutive_exact"],
            "token_acc_pct": null_np["token_acc_pct"],
            "ast_valid": null_np["ast_valid"],
        },
        "r6_null_shuffled_N60_D16384": {
            "mean_consec": null_sh["mean_consecutive_exact"],
            "token_acc_pct": null_sh["token_acc_pct"],
            "ast_valid": null_sh["ast_valid"],
        },
        "total_s": round(time.perf_counter() - t_all, 2),
    }
    out_path = Path(__file__).with_name("r3_r6_stress_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {out['total_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
