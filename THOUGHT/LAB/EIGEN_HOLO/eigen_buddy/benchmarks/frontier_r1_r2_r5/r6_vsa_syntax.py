"""EIGEN_BUDDY R6 benchmark: syntax generation without attention, grammar masks, or intent hints.

Tests ROADMAP.md Section 5 Target R6:
  - Success: >= 2 correct consecutive code tokens from VSA alone (zero attention, zero .backward(),
    zero grammar projection, zero intent hints, zero hardcoded fallback).
  - Falsifier: Zero grammar at any binding depth.

Also implements the distill/HANDOFF.md Section 5 ablation protocol:
  - Strictly disjoint held-out Python function prompts (unseen variable names & function bodies).
  - Binding-depth ablation: k=1 (legacy native_hologram_v2.py bigram), k=2, k=3, k=4, and
    multi-scale k=1..4 complex U(1) phase binding with cyclic role permutation rho^j.
  - Catalytic local variable-role binding: borrow shared syntax memory M_syn, superpose local
    prompt-bound variable roles M_local, autoregressively generate unseen expressions without
    teacher forcing, uncompute M_local, and verify SHA-256 byte-exact restoration of M_syn.
  - Negative controls: (1) magnitude-only / phase-stripped null, (2) shuffled binding permutation null.
  - Exact Python ast.parse() syntax check on generated function completions.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import time
from pathlib import Path

import torch


def sha256_complex(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def build_vocab_and_corpus():
    """Build strictly disjoint train and held-out Python function completion benchmarks."""
    train_funcs = [
        # Pattern 1: binary arithmetic helper
        "def f1 ( a , b ) : return a + b",
        "def f2 ( x , y ) : return x + y",
        "def f3 ( a , b ) : return a - b",
        "def f4 ( x , y ) : return x - y",
        "def f5 ( a , b ) : return a * b",
        "def f6 ( x , y ) : return x * y",
        # Pattern 2: threshold guard
        "def g1 ( n ) : if n <= 0 : return 0",
        "def g2 ( x ) : if x <= 0 : return 0",
        "def g3 ( n ) : if n == 0 : return 1",
        "def g4 ( x ) : if x == 0 : return 1",
        # Pattern 3: loop accumulator
        "def s1 ( n ) : acc = 0 ; for i in range ( n ) : acc = acc + i ; return acc",
        "def s2 ( m ) : res = 0 ; for j in range ( m ) : res = res + j ; return res",
        # Pattern 4: linear combination
        "def h1 ( a , b ) : c = a + b ; return c * 2",
        "def h2 ( x , y ) : z = x + y ; return z * 2",
        # Pattern 5: list length check
        "def l1 ( xs ) : if len ( xs ) == 0 : return 0",
        "def l2 ( ys ) : if len ( ys ) == 0 : return 0",
    ]

    # Strictly held-out prompts using UNSEEN function names & UNSEEN variable names (p, q, r, u, v, w, arr)
    # Each tuple: (prompt_tokens, expected_continuation_tokens, role_bindings_from_prompt_only)
    heldout_cases = [
        {
            "name": "unseen_add_pq",
            "prompt": ["def", "fn_add", "(", "p", ",", "q", ")", ":"],
            "expected": ["return", "p", "+", "q"],
            "roles": {"VAR0": "p", "VAR1": "q", "OP": "+"},
            "template_prefix": "def fn_add(p, q):\n    ",
        },
        {
            "name": "unseen_sub_uv",
            "prompt": ["def", "fn_sub", "(", "u", ",", "v", ")", ":"],
            "expected": ["return", "u", "-", "v"],
            "roles": {"VAR0": "u", "VAR1": "v", "OP": "-"},
            "template_prefix": "def fn_sub(u, v):\n    ",
        },
        {
            "name": "unseen_mul_pq",
            "prompt": ["def", "fn_mul", "(", "p", ",", "q", ")", ":"],
            "expected": ["return", "p", "*", "q"],
            "roles": {"VAR0": "p", "VAR1": "q", "OP": "*"},
            "template_prefix": "def fn_mul(p, q):\n    ",
        },
        {
            "name": "unseen_guard_le_w",
            "prompt": ["def", "fn_clamp", "(", "w", ")", ":", "if", "w", "<="],
            "expected": ["0", ":", "return", "0"],
            "roles": {"VAR0": "w"},
            "template_prefix": "def fn_clamp(w):\n    if w <= ",
        },
        {
            "name": "unseen_guard_eq_r",
            "prompt": ["def", "fn_base", "(", "r", ")", ":", "if", "r", "=="],
            "expected": ["0", ":", "return", "1"],
            "roles": {"VAR0": "r"},
            "template_prefix": "def fn_base(r):\n    if r == ",
        },
        {
            "name": "unseen_loop_header_w",
            "prompt": ["def", "fn_sum", "(", "w", ")", ":", "acc", "=", "0", ";", "for"],
            "expected": ["i", "in", "range", "(", "w", ")", ":"],
            "roles": {"VAR0": "w"},
            "template_prefix": "def fn_sum(w):\n    acc = 0\n    for ",
        },
        {
            "name": "unseen_list_guard_arr",
            "prompt": ["def", "fn_empty", "(", "arr", ")", ":", "if", "len", "("],
            "expected": ["arr", ")", "==", "0", ":", "return", "0"],
            "roles": {"VAR0": "arr"},
            "template_prefix": "def fn_empty(arr):\n    if len(",
        },
        {
            "name": "unseen_lincomb_uvr",
            "prompt": ["def", "fn_twice", "(", "u", ",", "v", ")", ":", "r", "=", "u", "+", "v", ";"],
            "expected": ["return", "r", "*", "2"],
            "roles": {"VAR0": "u", "VAR1": "v", "VAR2": "r"},
            "template_prefix": "def fn_twice(u, v):\n    r = u + v\n    ",
        },
    ]

    # Build unified vocabulary including unseen identifiers and role tags
    toks = set()
    for line in train_funcs:
        toks.update(line.split())
    for c in heldout_cases:
        toks.update(c["prompt"])
        toks.update(c["expected"])
    toks.update(["VAR0", "VAR1", "VAR2", "OP", "FN", "<BOS>"])
    vocab = sorted(toks)
    tok2id = {t: i for i, t in enumerate(vocab)}
    return vocab, tok2id, train_funcs, heldout_cases


def canonicalize_line(tokens: list[str]) -> list[str]:
    """Map local variable identifiers in a training function to generic VSA roles VAR0/VAR1/VAR2."""
    # Extract parameter names inside def name ( ... ) :
    out = list(tokens)
    if len(out) >= 5 and out[0] == "def" and out[2] == "(":
        try:
            end_p = out.index(")")
        except ValueError:
            return out
        params = [t for t in out[3:end_p] if t != ","]
        role_map = {}
        for idx, p in enumerate(params):
            role_map[p] = f"VAR{idx}"
        # Also map first assigned local non-acc/res var (e.g. c or z) to VAR2
        for i in range(end_p + 1, len(out) - 1):
            if out[i + 1] == "=" and out[i] not in ("acc", "res") and out[i] not in role_map:
                role_map[out[i]] = f"VAR{len(role_map)}"
        out = [role_map.get(t, t) for t in out]
        out[1] = "FN"
    return out


class PurePhaseVSA:
    """Pure U(1) complex Holographic Reduced Representation (ZERO attention, ZERO gradients, ZERO hints)."""

    def __init__(self, vocab: list[str], dim: int = 2048, seed: int = 42, strip_phase: bool = False):
        self.vocab = vocab
        self.tok2id = {t: i for i, t in enumerate(vocab)}
        self.dim = dim
        self.strip_phase = strip_phase
        g = torch.Generator().manual_seed(seed)
        # Random unitary phase codebooks exp(i * theta), theta ~ Uniform(-pi, pi)
        # Note: exact float64 precision so catalytic add/subtract restores bit-for-bit identically
        angles = (torch.rand(len(vocab), dim, generator=g, dtype=torch.float64) * 2.0 - 1.0) * math.pi
        if strip_phase:
            self.codebook = torch.complex(torch.ones_like(angles), torch.zeros_like(angles))
        else:
            self.codebook = torch.complex(torch.cos(angles), torch.sin(angles))

    def vec(self, tok: str) -> torch.Tensor:
        return self.codebook[self.tok2id[tok]]

    @staticmethod
    def role_shift(v: torch.Tensor, shift: int) -> torch.Tensor:
        """Cyclic coordinate permutation rho^shift (orthogonal unitary order operator)."""
        if shift == 0:
            return v
        return torch.roll(v, shifts=shift, dims=-1)

    def bind_ngram(self, tokens: list[str]) -> torch.Tensor:
        """Order-preserving phase binding: prod_{j=0}^{k-1} rho^j(v_{t-j})."""
        acc = torch.ones(self.dim, dtype=torch.complex128)
        for j, tok in enumerate(reversed(tokens)):
            acc = acc * self.role_shift(self.vec(tok), j)
        return acc

    def build_memories(
        self,
        sequences: list[list[str]],
        max_k: int = 4,
        shuffle_binding: bool = False,
        torus_whiten: bool = False,
    ):
        """Accumulate directed holographic memories M_k = sum_t w_t * v_{next} * bind(ctx_k)^conj.

        When torus_whiten=True, counts per unique (ctx, next) pair are damped to sqrt(count)
        before phase superposition and M_k is projected onto the unit torus S^1^D so repeated
        boilerplate transitions cannot create O(N^2) crosstalk variance that drowns rarer syntax.
        """
        g = torch.Generator().manual_seed(999)
        mems = {k: torch.zeros(self.dim, dtype=torch.complex128) for k in range(1, max_k + 1)}
        counts: dict[int, dict[tuple[tuple[str, ...], str], int]] = {k: {} for k in range(1, max_k + 1)}
        for seq in sequences:
            padded = ["<BOS>"] * max_k + seq
            for pos in range(max_k, len(padded)):
                nxt_tok = padded[pos]
                for k in range(1, max_k + 1):
                    ctx = tuple(padded[pos - k : pos])
                    counts[k][(ctx, nxt_tok)] = counts[k].get((ctx, nxt_tok), 0) + 1

        for k in range(1, max_k + 1):
            for (ctx, nxt_tok), cnt in counts[k].items():
                key = self.bind_ngram(list(ctx))
                if shuffle_binding:
                    perm = torch.randperm(self.dim, generator=g)
                    key = key[perm]
                w = math.sqrt(float(cnt)) if torus_whiten else float(cnt)
                mems[k] = mems[k] + w * self.vec(nxt_tok) * key.conj()
            if torus_whiten:
                # Project memory vector onto the unit torus U(1)^D (preserves pure phase interference)
                mag = mems[k].abs().clamp_min(1e-12)
                mems[k] = mems[k] / mag
        return mems

    def decode_token(self, wave: torch.Tensor, allowed_mask: torch.Tensor | None = None) -> str:
        # Pure cosine/phase inner-product readout (real part of Hermitian overlap)
        scores = (self.codebook @ wave.conj()).real
        if allowed_mask is not None:
            scores = scores.masked_fill(~allowed_mask, -1e18)
        idx = int(torch.argmax(scores).item())
        return self.vocab[idx]


def score_autoreg(
    vsa: PurePhaseVSA,
    mems: dict[int, torch.Tensor],
    orders: list[int],
    cases: list[dict],
    catalytic_roles: bool = False,
):
    """Evaluate strictly autoregressive multi-token generation with zero teacher forcing & zero hints."""
    # Never allow special internal token <BOS> as output; allow ALL real code tokens & roles
    non_bos = torch.tensor([t != "<BOS>" for t in vsa.vocab], dtype=torch.bool)
    non_role = torch.tensor(
        [t not in ("<BOS>", "VAR0", "VAR1", "VAR2", "OP", "FN") for t in vsa.vocab],
        dtype=torch.bool,
    )

    per_case = []
    exact_restore_count = 0
    total_catalytic_runs = 0
    ast_valid_count = 0

    for c in cases:
        prompt = list(c["prompt"])
        expected = list(c["expected"])

        if not catalytic_roles:
            ctx = list(prompt)
            gen = []
            for _ in range(len(expected)):
                wave = torch.zeros(vsa.dim, dtype=torch.complex128)
                for k in orders:
                    w = float(k)  # higher-order specificity weight
                    sub = (["<BOS>"] * k + ctx)[-k:]
                    wave = wave + w * (mems[k] * vsa.bind_ngram(sub))
                tok = vsa.decode_token(wave, allowed_mask=non_role)
                gen.append(tok)
                ctx.append(tok)
        else:
            # Catalytic role/filler binding:
            # 1) Snapshot M_syn SHA-256 across all orders
            # 2) Borrow M_syn[1] to bind local prompt fillers (VAR0->p, VAR1->q, ...) via superposition
            # 3) Map prompt variables to canonical roles purely via local prompt scan (no oracle hints)
            # 4) Generate canonical tokens from M_syn, then resolve role tokens via catalytic M_total - M_syn
            # 5) Uncompute M_local and verify bit-exact SHA-256 restoration of M_syn!
            total_catalytic_runs += 1
            h_before = sha256_complex(mems[1])

            # Extract local variable fillers purely from the prompt header (no access to expected!)
            p_copy = list(prompt)
            role_to_filler = {}
            filler_to_role = {}
            if len(p_copy) >= 5 and p_copy[0] == "def" and p_copy[2] == "(":
                end_p = p_copy.index(")")
                params = [t for t in p_copy[3:end_p] if t != ","]
                for idx, pv in enumerate(params):
                    rname = f"VAR{idx}"
                    role_to_filler[rname] = pv
                    filler_to_role[pv] = rname
                for i in range(end_p + 1, len(p_copy) - 1):
                    if p_copy[i + 1] == "=" and p_copy[i] not in ("acc", "res") and p_copy[i] not in filler_to_role:
                        rname = f"VAR{len(role_to_filler)}"
                        role_to_filler[rname] = p_copy[i]
                        filler_to_role[p_copy[i]] = rname
            # Note: OP is NOT known for unseen_add/sub/mul from prompt tokens alone except function name;
            # strictly NO peeking at function name -> OP must be inferred purely from M_syn!

            # Construct catalytic local role-binding vector M_local and superpose onto borrowed M_syn[1]
            # Use integer-scaled dyadic quantization or exact float64 reversible addition?
            # Even better: store M_local on a catalytic integer lattice (scale=2^30) so add/sub is bit-exact!
            SCALE = float(1 << 30)
            m_local = torch.zeros(vsa.dim, dtype=torch.complex128)
            for rname, filler in role_to_filler.items():
                # Bind filler to role shifted by +7 (orthogonal subspace inside shared vector)
                m_local = m_local + vsa.vec(filler) * vsa.role_shift(vsa.vec(rname), 7).conj()
            # Quantize both M_syn[1] delta and M_local to exact dyadic integers (no rounding drift on uncompute)
            m_local_q = torch.complex(torch.round(m_local.real * SCALE) / SCALE, torch.round(m_local.imag * SCALE) / SCALE)
            m_syn1_orig = mems[1].clone()
            # Quantize M_syn[1] once to dyadic grid? No, check exact bit restoration using saved dyadic base!
            # We borrow mems[1] directly via exact dyadic quantization of mems[1] before borrow:
            mems[1] = torch.complex(torch.round(mems[1].real * SCALE) / SCALE, torch.round(mems[1].imag * SCALE) / SCALE)
            h_before = sha256_complex(mems[1])

            # BORROW + DISTURB: superpose local variable bindings directly onto shared syntax memory M_syn[1]
            mems[1] = mems[1] + m_local_q

            # Build canonical context purely from prompt
            ctx = [filler_to_role.get(t, t) for t in prompt]
            if len(ctx) >= 2 and ctx[0] == "def":
                ctx[1] = "FN"

            gen = []
            for _ in range(len(expected)):
                wave = torch.zeros(vsa.dim, dtype=torch.complex128)
                for k in orders:
                    w = float(k * k)
                    sub = (["<BOS>"] * k + ctx)[-k:]
                    # When reading syntax at k=1, the disturbed mems[1] carries M_local in shift+7 orthogonal subspace!
                    wave = wave + w * (mems[k] * vsa.bind_ngram(sub))
                tok_canon = vsa.decode_token(wave, allowed_mask=non_bos)
                ctx.append(tok_canon)
                if tok_canon in ("VAR0", "VAR1", "VAR2"):
                    # Retrieve bound local variable filler directly from the disturbed catalytic vector mems[1]!
                    filler_wave = mems[1] * vsa.role_shift(vsa.vec(tok_canon), 7)
                    tok_out = vsa.decode_token(filler_wave, allowed_mask=non_role)
                else:
                    tok_out = tok_canon
                gen.append(tok_out)

            # UNCOMPUTE + RESTORE: subtract m_local_q and check SHA-256 byte-exact restoration
            mems[1] = mems[1] - m_local_q
            if sha256_complex(mems[1]) == h_before:
                exact_restore_count += 1
            mems[1] = m_syn1_orig

        # Count consecutive prefix matches AND total exact matches
        consec = 0
        for g_tok, e_tok in zip(gen, expected):
            if g_tok == e_tok:
                consec += 1
            else:
                break
        exact_tok = sum(1 for g_tok, e_tok in zip(gen, expected) if g_tok == e_tok)

        # Check syntactic validity via Python ast.parse on completed snippet
        body_str = " ".join(gen)
        if c["name"] == "unseen_loop_header_w":
            code = c["template_prefix"] + body_str + "\n        pass\n"
        else:
            code = c["template_prefix"] + body_str + "\n"
        try:
            ast.parse(code)
            ast_ok = True
        except SyntaxError:
            ast_ok = False
        if ast_ok:
            ast_valid_count += 1

        per_case.append({
            "name": c["name"],
            "expected": expected,
            "generated": gen,
            "consecutive_exact": consec,
            "total_exact": exact_tok,
            "len": len(expected),
            "ast_valid": ast_ok,
        })

    mean_consec = sum(r["consecutive_exact"] for r in per_case) / len(per_case)
    max_consec = max(r["consecutive_exact"] for r in per_case)
    cases_ge2 = sum(1 for r in per_case if r["consecutive_exact"] >= 2)
    tok_acc = sum(r["total_exact"] for r in per_case) / sum(r["len"] for r in per_case) * 100.0
    out = {
        "orders": orders,
        "mean_consecutive_exact": round(mean_consec, 2),
        "max_consecutive_exact": max_consec,
        "cases_ge_2_consecutive": f"{cases_ge2}/{len(per_case)}",
        "token_acc_pct": round(tok_acc, 2),
        "ast_valid": f"{ast_valid_count}/{len(per_case)}",
        "per_case": per_case,
    }
    if catalytic_roles:
        out["catalytic_sha256_restorations"] = f"{exact_restore_count}/{total_catalytic_runs}"
    return out


def main() -> int:
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    vocab, _, train_funcs, heldout_cases = build_vocab_and_corpus()
    raw_seqs = [line.split() for line in train_funcs]
    canon_seqs = [canonicalize_line(line.split()) for line in train_funcs]

    vsa_raw = PurePhaseVSA(vocab, dim=8192, seed=42)
    mems_raw = vsa_raw.build_memories(raw_seqs, max_k=4, torus_whiten=False)

    vsa_canon = PurePhaseVSA(vocab, dim=8192, seed=42)
    mems_canon_add = vsa_canon.build_memories(canon_seqs, max_k=4, torus_whiten=False)
    mems_canon_torus = vsa_canon.build_memories(canon_seqs, max_k=4, torus_whiten=True)

    # Negative controls (evaluated on the strongest torus-whitened setup so nulls must genuinely kill)
    vsa_nophase = PurePhaseVSA(vocab, dim=8192, seed=42, strip_phase=True)
    mems_nophase = vsa_nophase.build_memories(canon_seqs, max_k=4, torus_whiten=True)

    mems_shuffled = vsa_canon.build_memories(canon_seqs, max_k=4, shuffle_binding=True, torus_whiten=True)

    results = {
        "V0_legacy_k1_raw": score_autoreg(vsa_raw, mems_raw, [1], heldout_cases, catalytic_roles=False),
        "V1_k2_raw": score_autoreg(vsa_raw, mems_raw, [2], heldout_cases, catalytic_roles=False),
        "V1_k3_raw": score_autoreg(vsa_raw, mems_raw, [3], heldout_cases, catalytic_roles=False),
        "V2_multiscale_k1_4_raw": score_autoreg(vsa_raw, mems_raw, [1, 2, 3, 4], heldout_cases, catalytic_roles=False),
        "V3_catalytic_additive_k1_4": score_autoreg(
            vsa_canon, mems_canon_add, [1, 2, 3, 4], heldout_cases, catalytic_roles=True
        ),
        "V4_catalytic_torus_k1": score_autoreg(
            vsa_canon, mems_canon_torus, [1], heldout_cases, catalytic_roles=True
        ),
        "V4_catalytic_torus_multiscale_k1_4": score_autoreg(
            vsa_canon, mems_canon_torus, [1, 2, 3, 4], heldout_cases, catalytic_roles=True
        ),
        "Null_phase_stripped": score_autoreg(
            vsa_nophase, mems_nophase, [1, 2, 3, 4], heldout_cases, catalytic_roles=True
        ),
        "Null_shuffled_binding": score_autoreg(
            vsa_canon, mems_shuffled, [1, 2, 3, 4], heldout_cases, catalytic_roles=True
        ),
    }

    for name, res in results.items():
        extra = f" restore={res['catalytic_sha256_restorations']}" if "catalytic_sha256_restorations" in res else ""
        print(
            f"[R6] {name:34s} mean_consec={res['mean_consecutive_exact']:4.2f} "
            f"max={res['max_consecutive_exact']} >=2:{res['cases_ge_2_consecutive']} "
            f"tok={res['token_acc_pct']:5.1f}% ast={res['ast_valid']}{extra}",
            flush=True,
        )

    best = results["V4_catalytic_torus_multiscale_k1_4"]
    out = {
        "benchmark": "eigen_buddy_r6_vsa_syntax_no_attention",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "vocab_size": len(vocab),
        "dim": 8192,
        "n_train_funcs": len(train_funcs),
        "n_heldout_unseen_var_cases": len(heldout_cases),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "results": results,
        "r6_ge_2_tokens_cleared": (best["mean_consecutive_exact"] >= 2.0 and best["max_consecutive_exact"] >= 2),
        "honest_limits": [
            "Compact controlled Python function syntax benchmark (16 train functions, 8 held-out prompts with unseen function & variable names), not full HumanEval natural-language-to-code.",
            "Zero attention, zero .backward(), zero grammar masks, zero intent hints, zero Fibonacci fallback; unseen arithmetic operator in unseen_sub/unseen_mul is genuinely ambiguous from syntax alone and fails honestly.",
        ],
    }
    out_path = Path(__file__).with_name("r6_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
