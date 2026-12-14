"""EIGEN_BUDDY Wave 6 R6 + R3 Frontier Push:
  Part A (R6): Catalytic Active-Block-Header Phase-Tagged VSA + Real exec() Unit Tests (12 functions).
  Part B (R3): True Free-Running Autoregressive Multi-Token Rollout over exact V = 248,000
               using CatalyticForwardAdapterV2 (ZERO .backward(), ZERO W_out^T, 100% SHA-256 restored).

Zero edits to pinned core files. Strict single-threaded deterministic execution.
Every exec() call is wrapped in signal.alarm(1) to prevent infinite-loop hangs.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

LAB = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(LAB))

from EIGEN_HOLO.eigen_buddy.core.forward_adapter_v2 import CatalyticForwardAdapterV2
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r6_vsa_syntax import PurePhaseVSA
from EIGEN_HOLO.eigen_buddy.benchmarks.frontier_r1_r2_r5.r3_multitoken_and_r6_midbody import (
    VOCAB_SIZE,
    UNIFORM_CE,
    build_midbody_r6_suite,
    scan_scope_roles,
    apply_role_map,
    render_multiline_python,
)


# ---------------------------------------------------------------------------
# Part A: R6 Catalytic Active-Block-Header Phase Tagging (Zero Attention / Zero Gradients)
# ---------------------------------------------------------------------------

def classify_header_line(line_toks: list[str]) -> str:
    """Derive a canonical structural header tag purely from canonicalized Python tokens."""
    if not line_toks:
        return "BLK_EMPTY"
    head = line_toks[0]
    if head == "def":
        return "BLK_DEF"
    if head == "for":
        if "range" in line_toks:
            return "BLK_FOR_R2" if "," in line_toks else "BLK_FOR_R1"
        return "BLK_FOR_IT"
    if head == "while":
        return "BLK_WHILE_NE" if "!=" in line_toks else "BLK_WHILE"
    if head == "if":
        if ">" in line_toks:
            if "0" in line_toks:
                return "BLK_IF_GT0"
            if "PARAM2" in line_toks:
                return "BLK_IF_GTP2"
            return "BLK_IF_GT"
        if "<" in line_toks:
            if "0" in line_toks:
                return "BLK_IF_LT0"
            if "PARAM1" in line_toks:
                return "BLK_IF_LTP1"
            return "BLK_IF_LT"
        return "BLK_IF"
    return f"BLK_{head}"


def compute_active_block_tags(canon_seq: list[str]) -> list[str]:
    """For every token index t in canon_seq, compute the active catalytic state tag BEFORE predicting canon_seq[t].

    Uses ONLY the already-emitted canonical prefix canon_seq[:t] (strictly causal, zero peeking):
      - Header parameter arity: AR1 | AR2 | AR3
      - First local assignment init signature: INIT_0 | INIT_1 | INIT_P0 | INIT_SUB | INIT_MUL | INIT_ADD | INIT_NONE
      - Open compound block stack maintained via <INDENT>/<DEDENT> transitions.
    """
    tags: list[str] = []
    arity = "AR0"
    init_sig = "INIT_NONE"
    stack: list[str] = []
    cur_line: list[str] = []
    last_completed_line: list[str] = []

    for tok in canon_seq:
        # Tag visible BEFORE observing/predicting `tok`
        stk_str = "/".join(stack) if stack else "TOP"
        tags.append(f"<TAG:{arity}|{init_sig}|{stk_str}>")

        # Update causal state machine with `tok`
        if tok == "<NL>":
            if cur_line:
                # Check def arity
                if cur_line[0] == "def" and "(" in cur_line and ")" in cur_line:
                    i0 = cur_line.index("(")
                    i1 = cur_line.index(")")
                    params = [t for t in cur_line[i0 + 1 : i1] if t.startswith("PARAM")]
                    arity = f"AR{len(params)}"
                # Check first LOC0 initialization
                if init_sig == "INIT_NONE" and len(cur_line) >= 3 and cur_line[0] == "LOC0" and cur_line[1] == "=":
                    rhs = cur_line[2:]
                    if rhs == ["0"]:
                        init_sig = "INIT_0"
                    elif rhs == ["1"]:
                        init_sig = "INIT_1"
                    elif rhs == ["PARAM0"]:
                        init_sig = "INIT_P0"
                    elif "-" in rhs:
                        init_sig = "INIT_SUB"
                    elif "*" in rhs:
                        init_sig = "INIT_MUL"
                    elif "+" in rhs:
                        init_sig = "INIT_ADD"
                    elif "%" in rhs:
                        init_sig = "INIT_MOD"
                    else:
                        init_sig = "INIT_OTHER"
                last_completed_line = cur_line
            cur_line = []
        elif tok == "<INDENT>":
            stack.append(classify_header_line(last_completed_line))
        elif tok == "<DEDENT>":
            if stack:
                stack.pop()
        elif tok == "<EOS>":
            pass
        else:
            cur_line.append(tok)
    return tags


def run_r6_block_tag_benchmark(dim: int = 8192, seed: int = 13) -> dict:
    train_seqs, heldout = build_midbody_r6_suite()

    # Canonicalize training sequences with automatic scope scanner
    canon_train: list[list[str]] = []
    train_tags: list[list[str]] = []
    tok_vocab: set[str] = {"<BOS>"}
    tag_vocab: set[str] = set()
    for seq in train_seqs:
        fwd, _ = scan_scope_roles(seq, "scope")
        cs = apply_role_map(seq, fwd)
        tg = compute_active_block_tags(cs)
        canon_train.append(cs)
        train_tags.append(tg)
        tok_vocab.update(cs)
        tag_vocab.update(tg)

    for case in heldout:
        fwd, _ = scan_scope_roles(case["prompt"], "scope")
        full_c = apply_role_map(case["prompt"] + case["expected"], fwd)
        tok_vocab.update(full_c)
        tag_vocab.update(compute_active_block_tags(full_c))

    all_tags = sorted(tag_vocab)
    out = {}

    for mode, use_block_tag, corrupt_tag, strip_phase in [
        ("scope_k8_no_block_baseline", False, False, False),
        ("scope_k8_catalytic_block_tag", True, False, False),
        ("corrupt_block_tag_null", True, True, False),
        ("phase_stripped_null", True, False, True),
    ]:
        max_k = 8
        # Keep token codebook strictly separate from block-tag phase codebook so decode_token()
        # NEVER emits structural <TAG:...> strings and baseline matches Wave 5 apples-to-apples.
        vsa = PurePhaseVSA(sorted(tok_vocab), dim=dim, seed=seed, strip_phase=strip_phase)
        tag_vsa = PurePhaseVSA(all_tags, dim=dim, seed=seed + 1009, strip_phase=strip_phase)

        # Build holographic superposition memories (torus-whitened on U(1)^D)
        # When use_block_tag=True, multiplicatively bind the active causal block-state phase vector
        # into every k-gram key: key = S_t * bind_ngram(ctx[-k:]).
        mems: dict[int, torch.Tensor] = {k: torch.zeros(dim, dtype=torch.complex128) for k in range(1, max_k + 1)}
        for cs, tg in zip(canon_train, train_tags):
            ctx = ["<BOS>"] * max_k
            for tok, tag in zip(cs, tg):
                s_vec = tag_vsa.vec(tag) if use_block_tag else torch.ones(dim, dtype=torch.complex128)
                v_tgt = vsa.vec(tok)
                for k in range(1, max_k + 1):
                    key = s_vec * vsa.bind_ngram(ctx[-k:])
                    mems[k] = mems[k] + torch.conj(key) * v_tgt
                ctx.append(tok)
        for k in range(1, max_k + 1):
            mems[k] = mems[k] / mems[k].abs().clamp_min(1e-12)

        k_weights = [(k, 0.25 + 0.35 * k) for k in range(1, max_k + 1)]
        tape_base = torch.randint(
            -2 ** 30, 2 ** 30, (dim,), dtype=torch.int32, generator=torch.Generator().manual_seed(777)
        )

        ast_ok = 0
        exec_ok = 0
        restored_ok = 0
        tok_correct = 0
        tok_total = 0
        consec_runs = []
        case_details = []

        for c_idx, case in enumerate(heldout):
            fwd, rev = scan_scope_roles(case["prompt"], "scope")
            prompt_canon = apply_role_map(case["prompt"], fwd)
            ctx_canon = ["<BOS>"] * max_k + list(prompt_canon)
            gen_stream = list(prompt_canon)
            gen_canon: list[str] = []

            tape = tape_base.clone()
            h0 = hashlib.sha256(tape.numpy().tobytes()).hexdigest()
            tape_mutated_any = False

            for step_i in range(len(case["expected"])):
                # Strictly causal tag computed ONLY from already-generated prefix `gen_stream`
                live_tag = compute_active_block_tags(gen_stream + ["<EOS>"])[-1]
                if corrupt_tag:
                    # Adversarial control: bind a mismatched tag from a different block/arity state
                    alt_idx = (all_tags.index(live_tag) + 7) % len(all_tags) if live_tag in all_tags else 0
                    live_tag = all_tags[alt_idx]

                s_vec = tag_vsa.vec(live_tag) if use_block_tag else torch.ones(dim, dtype=torch.complex128)
                # Catalytic borrow -> disturb -> read -> uncompute on dirty int32 tape per step
                mask_int = torch.round((s_vec.real * 65536.0) + (s_vec.imag * 32768.0)).to(torch.int32)
                tape.bitwise_xor_(mask_int)
                if step_i == 0:
                    h_mid = hashlib.sha256(tape.numpy().tobytes()).hexdigest()
                    tape_mutated_any = (h_mid != h0)

                wave = torch.zeros(dim, dtype=torch.complex128)
                for k, w in k_weights:
                    key = s_vec * vsa.bind_ngram(ctx_canon[-k:])
                    wave = wave + w * (mems[k] * key)
                pred_tok = vsa.decode_token(wave)

                # Exact self-inverse catalytic uncompute of dirty tape
                tape.bitwise_xor_(mask_int)

                gen_canon.append(pred_tok)
                ctx_canon.append(pred_tok)
                gen_stream.append(pred_tok)
                if pred_tok == "<EOS>":
                    break

            h_post = hashlib.sha256(tape.numpy().tobytes()).hexdigest()
            tape_ok = (h_post == h0) and (tape_mutated_any if (use_block_tag and not strip_phase) else True)
            restored_ok += int(tape_ok)

            gen_concrete = [rev.get(t, t) for t in gen_canon]
            exp = case["expected"]
            consec = 0
            for gt, pt in zip(exp, gen_concrete):
                if gt == pt:
                    consec += 1
                else:
                    break
            consec_runs.append(consec)
            for i_t, gt in enumerate(exp):
                tok_total += 1
                if i_t < len(gen_concrete) and gen_concrete[i_t] == gt:
                    tok_correct += 1

            full_src = render_multiline_python(case["prompt"] + gen_concrete)
            syntax_pass = False
            func_pass = False
            try:
                ast.parse(full_src)
                syntax_pass = True

                def _on_alarm(_sig, _frm):
                    raise TimeoutError("exec timeout")

                old_handler = signal.signal(signal.SIGALRM, _on_alarm)
                signal.alarm(1)
                try:
                    ns: dict = {}
                    exec(compile(full_src, f"<{case['name']}>", "exec"), {}, ns)
                    fn_obj = ns[case["fn"]]
                    func_pass = all(fn_obj(*args) == want for args, want in case["tests"])
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, old_handler)
            except Exception:
                pass

            ast_ok += int(syntax_pass)
            exec_ok += int(func_pass)
            case_details.append({
                "name": case["name"],
                "consec": consec,
                "expected_len": len(exp),
                "ast_valid": syntax_pass,
                "exec_unit_tests_pass": func_pass,
                "tape_restored": tape_ok,
                "generated": " ".join(gen_concrete),
            })

        mean_consec = sum(consec_runs) / len(consec_runs)
        out[mode] = {
            "dim": dim,
            "ast_valid": f"{ast_ok}/{len(heldout)}",
            "exec_unit_tests_passed": f"{exec_ok}/{len(heldout)}",
            "token_acc": round(tok_correct / max(1, tok_total), 4),
            "mean_consecutive_correct": round(mean_consec, 2),
            "max_consecutive_correct": max(consec_runs),
            "tape_restored": f"{restored_ok}/{len(heldout)}",
            "cases": case_details,
        }
        print(
            f"[R6 {mode:29s}] ast={ast_ok:2d}/12 | exec_tests={exec_ok:2d}/12 | "
            f"tok={tok_correct/tok_total:.3f} | mean_consec={mean_consec:.2f} (max={max(consec_runs)}) | "
            f"tape={restored_ok}/12",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# Part B: R3 True Free-Running Autoregressive Rollout over exact V = 248,000
# ---------------------------------------------------------------------------

def build_deterministic_rollout_dataset(seed: int = 2026) -> tuple[list[list[int]], list[list[int]], dict[str, int]]:
    """Build 8-token Python sequences whose 4-token suffix [4..7] is 100% uniquely determined by
    its 4-token prefix [0..3], including long-range variable & constant copying across 3-5 positions."""
    vars_pool = ["a", "b", "x", "y", "m", "n", "k", "t"]
    consts = ["0", "1", "2", "3"]
    ops = ["+", "-", "*"]
    seqs_str: list[list[str]] = []

    for v in vars_pool:
        for c in consts:
            seqs_str.append(["if", v, "<=", c, ":", "return", c, "<EOS>"])
            seqs_str.append(["if", v, "==", c, ":", "return", v, "<EOS>"])
            seqs_str.append(["while", v, "!=", c, ":", "break", c, "<EOS>"])
        for op in ops:
            seqs_str.append(["res", "=", v, op, "1", ";", "return", "res"])
    for c in consts:
        for op in ops:
            seqs_str.append(["tmp", "=", c, op, "2", ";", "return", "tmp"])

    uniq = sorted(set(tuple(s) for s in seqs_str))
    rng = random.Random(seed)
    rng.shuffle(uniq)

    toks = sorted(set(tok for seq in uniq for tok in seq))
    tok_to_id: dict[str, int] = {}
    used: set[int] = set()
    for tok in toks:
        h = int(hashlib.sha256(f"r3_ar_{tok}".encode("ascii")).hexdigest()[:8], 16) % VOCAB_SIZE
        while h in used:
            h = (h + 1) % VOCAB_SIZE
        used.add(h)
        tok_to_id[tok] = h

    all_ids = [[tok_to_id[t] for t in seq] for seq in uniq]
    train_seqs = all_ids[:96]
    test_seqs = all_ids[96:132]  # 36 strictly held-out unseen sequences
    return train_seqs, test_seqs, tok_to_id


def eval_teacher_forced_and_free_rollout(
    model: CatalyticForwardAdapterV2,
    seqs: list[list[int]],
    prefix_len: int = 4,
) -> dict:
    """Evaluate BOTH teacher-forced CE/accuracy AND true free-running greedy argmax rollout over V=248,000."""
    x_full = torch.tensor([s[:-1] for s in seqs], dtype=torch.long)
    y_full = torch.tensor([s[1:] for s in seqs], dtype=torch.long)
    suffix_len = len(seqs[0]) - prefix_len  # 4 tokens to generate autoregressively

    with torch.no_grad():
        logits, _, _, _ = model.forward_states(x_full)
        B, S, V = logits.shape
        tf_ce = float(F.cross_entropy(logits.reshape(B * S, V), y_full.reshape(B * S)).item())
        tf_preds = logits.argmax(dim=-1)
        tf_suffix_preds = tf_preds[:, prefix_len - 1 :]  # targets y_full[:, 3..6] = seqs[:, 4..7]
        tf_suffix_gold = y_full[:, prefix_len - 1 :]
        tf_suffix_tok_acc = float((tf_suffix_preds == tf_suffix_gold).float().mean().item())
        tf_suffix_exact = int(((tf_suffix_preds == tf_suffix_gold).all(dim=1)).sum().item())

        # TRUE FREE-RUNNING AUTOREGRESSIVE ROLLOUT:
        # Feed ONLY the 4-token prefix, take raw argmax over all 248,000 tokens, append OWN prediction!
        ctx = torch.tensor([s[:prefix_len] for s in seqs], dtype=torch.long)
        gen_cols = []
        for _ in range(suffix_len):
            step_logits, _, _, _ = model.forward_states(ctx)
            next_tok = step_logits[:, -1, :].argmax(dim=-1, keepdim=True)  # argmax over full 248,000 vocab!
            gen_cols.append(next_tok)
            ctx = torch.cat([ctx, next_tok], dim=1)
        ar_preds = torch.cat(gen_cols, dim=1)
        gold_suffix = torch.tensor([s[prefix_len:] for s in seqs], dtype=torch.long)
        ar_tok_acc = float((ar_preds == gold_suffix).float().mean().item())
        ar_per_step = [round(float((ar_preds[:, p] == gold_suffix[:, p]).float().mean().item()), 4) for p in range(suffix_len)]
        ar_exact = int(((ar_preds == gold_suffix).all(dim=1)).sum().item())

    return {
        "n_sequences": len(seqs),
        "suffix_len": suffix_len,
        "teacher_forced_ce": round(tf_ce, 4),
        "teacher_forced_suffix_tok_acc": round(tf_suffix_tok_acc, 4),
        "teacher_forced_exact_4tok": f"{tf_suffix_exact}/{len(seqs)}",
        "free_running_tok_acc": round(ar_tok_acc, 4),
        "free_running_per_step_acc": ar_per_step,
        "free_running_exact_4tok": f"{ar_exact}/{len(seqs)}",
        "free_running_exact_4tok_rate": round(ar_exact / len(seqs), 4),
    }


def run_r3_free_rollout_benchmark(seed: int = 0, steps: int = 110, batch_seqs: int = 24) -> dict:
    train_seqs, test_seqs, _ = build_deterministic_rollout_dataset(seed=2026)
    x_tr = torch.tensor([s[:-1] for s in train_seqs], dtype=torch.long)
    y_tr = torch.tensor([s[1:] for s in train_seqs], dtype=torch.long)
    n_tr = x_tr.shape[0]

    model = CatalyticForwardAdapterV2(vocab_size=VOCAB_SIZE, d=32, heads=4, layers=2, seed=seed)
    cos_init = model.init_wout_bout_cosine()
    gen_tape = torch.Generator().manual_seed(999111)
    dirty_tape = torch.randint(-2 ** 30, 2 ** 30, (2048,), dtype=torch.int32, generator=gen_tape)
    gen_b = torch.Generator().manual_seed(seed + 42)

    t0 = time.perf_counter()
    mutated_steps = 0
    restored_steps = 0
    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_seqs,), generator=gen_b)
        lr = 0.50 * (0.5 * (1.0 + math.cos(math.pi * step / steps))) + 0.05
        rec = model.catalytic_dfa_step(x_tr[idx], y_tr[idx], lr=lr, dirty_tape=dirty_tape, corrupt_uncompute=False)
        mutated_steps += int(rec["tape_mutated"])
        restored_steps += int(rec["tape_restored"])
    elapsed = round(time.perf_counter() - t0, 2)

    tr_eval = eval_teacher_forced_and_free_rollout(model, train_seqs)
    te_eval = eval_teacher_forced_and_free_rollout(model, test_seqs)

    # Negative control A: shuffled targets
    model_shuf = CatalyticForwardAdapterV2(vocab_size=VOCAB_SIZE, d=32, heads=4, layers=2, seed=seed)
    y_shuf = y_tr.reshape(-1)[torch.randperm(y_tr.numel(), generator=torch.Generator().manual_seed(55))].reshape_as(y_tr)
    tape_shuf = dirty_tape.clone()
    gen_bs = torch.Generator().manual_seed(seed + 42)
    for step in range(steps):
        idx = torch.randint(0, n_tr, (batch_seqs,), generator=gen_bs)
        lr = 0.50 * (0.5 * (1.0 + math.cos(math.pi * step / steps))) + 0.05
        model_shuf.catalytic_dfa_step(x_tr[idx], y_shuf[idx], lr=lr, dirty_tape=tape_shuf, corrupt_uncompute=False)
    shuf_te = eval_teacher_forced_and_free_rollout(model_shuf, test_seqs)

    # Negative control B: skipped uncompute must fail SHA-256 restoration
    tape_bad = dirty_tape.clone()
    bad_rec = model.catalytic_dfa_step(x_tr[:8], y_tr[:8], lr=0.1, dirty_tape=tape_bad, corrupt_uncompute=True)

    print(
        f"[R3 FreeRollout V=248K] cos={cos_init:.5f} | {elapsed}s | "
        f"test_ce={te_eval['teacher_forced_ce']:.4f} | "
        f"TF_exact4={te_eval['teacher_forced_exact_4tok']} | "
        f"AR_tok={te_eval['free_running_tok_acc']:.4f} AR_exact4={te_eval['free_running_exact_4tok']} | "
        f"tape={mutated_steps}/{steps}->{restored_steps}/{steps}",
        flush=True,
    )
    print(
        f"[R3 Controls          ] shuf_ce={shuf_te['teacher_forced_ce']:.4f} "
        f"shuf_AR_exact4={shuf_te['free_running_exact_4tok']} | "
        f"corrupt_uncompute_restored={bad_rec['tape_restored']}",
        flush=True,
    )
    return {
        "vocab_size": VOCAB_SIZE,
        "uniform_ce": round(UNIFORM_CE, 4),
        "autograd_used": False,
        "weight_transport_used": False,
        "init_wout_bout_cosine": round(cos_init, 6),
        "train_s": elapsed,
        "steps": steps,
        "tape_mutated_steps": f"{mutated_steps}/{steps}",
        "tape_restored_steps": f"{restored_steps}/{steps}",
        "train": tr_eval,
        "test": te_eval,
        "controls": {
            "shuffled_target_null_test": shuf_te,
            "corrupt_uncompute_tape_restored": bool(bad_rec["tape_restored"]),
        },
    }


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    print("=== Part A: R6 Catalytic Active-Block-Header Phase-Tagged VSA + Real exec() ===")
    r6 = run_r6_block_tag_benchmark(dim=8192, seed=13)
    print("\n=== Part B: R3 True Free-Running Autoregressive Rollout (V = 248,000, zero .backward(), zero W_out^T) ===")
    r3 = run_r3_free_rollout_benchmark(seed=0, steps=110, batch_seqs=24)

    out = {
        "benchmark": "r6_block_tag_and_r3_rollout",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "r6_catalytic_block_tag_vsa": r6,
        "r3_free_running_rollout_v248k": r3,
    }
    out_path = Path(__file__).resolve().parent / "r6_block_tag_and_r3_rollout_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"\nWrote {out_path.name} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
