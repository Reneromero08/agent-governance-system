"""E142: the learned order-finder.

FRAME: bridge

CONSTRUCTION INPUTS: the public bits of (N, a), the split by N, the labels
r = ord_N(a), and the 2-layer MLP.
VERIFICATION INPUTS: the held-out N, the predicted r, pow(a,r,N)=1, the minimality over
the prime divisors of r, the exact match, and the shuffled-label null.

PREREG: goals/PREREG_E142_LEARNED_ORDER.md

The candidate: a small MLP on the bits of (N, a) might learn the order map and
generalize to unseen N. The predicted barrier: it memorizes the training N and the
held-out exact match is near zero.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from sympy import factorint, n_order, primerange

HERE = Path(__file__).resolve().parent
PREG = HERE.parent / "goals" / "PREREG_E142_LEARNED_ORDER.md"
OUT = HERE / "E142_learned_order.json"
SEED = 14200
PRIMES = [int(p) for p in primerange(3, 98)]
A_VALUES = [2, 3, 5, 7]
W = 14
HIDDEN = 256
EPOCHS = 2500
LR = 0.02
WD = 1e-4


def bits(x, w):
    return np.array([(x >> i) & 1 for i in range(w)], dtype=np.float64)


def build_data():
    ex = []
    for i, p in enumerate(PRIMES):
        for q in PRIMES[i + 1:]:
            N = p * q
            for a in A_VALUES:
                if math.gcd(a, N) != 1:
                    continue
                r = math.lcm(int(n_order(a, p)), int(n_order(a, q)))
                ex.append({"N": N, "a": a, "r": r, "p": p, "q": q})
    return ex


def exact_label(e):
    return pow(e["a"], e["r"], e["N"]) == 1 and minimal(e["a"], e["r"], e["N"])


def minimal(a, r, N):
    if r <= 1:
        return False
    for p in factorint(r):
        if pow(a, r // p, N) == 1:
            return False
    return True


def features(e):
    return np.concatenate([bits(e["N"], W), bits(e["a"], 3)])


def labels(e):
    return bits(e["r"], W)


def init_params(dim, hidden, w, rng):
    return [
        rng.normal(0.0, math.sqrt(2.0 / dim), (dim, hidden)),
        np.zeros(hidden),
        rng.normal(0.0, math.sqrt(2.0 / hidden), (hidden, w)),
        np.zeros(w),
    ]


def forward(params, X):
    W1, b1, W2, b2 = params
    H = np.maximum(X @ W1 + b1, 0.0)
    logits = H @ W2 + b2
    return H, logits


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def exact_match(P, Y):
    return np.mean(np.all((P > 0.5).astype(np.float64) == Y, axis=1))


def train(X, Y, Xte, Yte, seed, hidden=HIDDEN, epochs=EPOCHS):
    rng = np.random.default_rng(seed)
    params = init_params(X.shape[1], hidden, Y.shape[1], rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = X.shape[0]
    hist = []
    for t in range(1, epochs + 1):
        H, logits = forward(params, X)
        P = sigmoid(logits)
        Pc = np.clip(P, 1e-7, 1.0 - 1e-7)
        loss = -np.mean(Y * np.log(Pc) + (1.0 - Y) * np.log(1.0 - Pc))
        dlogits = (P - Y) / n
        W1, b1, W2, b2 = params
        dW2 = H.T @ dlogits + WD * W2
        db2 = dlogits.sum(axis=0)
        dH = (dlogits @ W2.T) * (H > 0.0)
        dW1 = X.T @ dH + WD * W1
        db1 = dH.sum(axis=0)
        grads = [dW1, db1, dW2, db2]
        for i, g in enumerate(grads):
            m[i] = beta1 * m[i] + (1.0 - beta1) * g
            v[i] = beta2 * v[i] + (1.0 - beta2) * (g * g)
            mh = m[i] / (1.0 - beta1 ** t)
            vh = v[i] / (1.0 - beta2 ** t)
            params[i] -= LR * mh / (np.sqrt(vh) + eps)
        if t % 100 == 0 or t == 1:
            hist.append({"epoch": t, "loss": float(loss),
                         "train_exact": float(exact_match(P, Y))})
    Ptr = sigmoid(forward(params, X)[1])
    Pte = sigmoid(forward(params, Xte)[1])
    train_bit = float(np.mean((Ptr > 0.5).astype(np.float64) == Y))
    train_exact = float(exact_match(Ptr, Y))
    return params, hist, train_exact, train_bit, float(exact_match(Pte, Yte))


def evaluate(params, X, Y, ex):
    P = sigmoid(forward(params, X)[1])
    pred = (P > 0.5).astype(np.int64)
    exact = np.all(pred == Y, axis=1)
    pow_ok = 0
    min_ok = 0
    for i, e in enumerate(ex):
        r = int(sum(int(pred[i, j]) << j for j in range(W)))
        if r > 0 and pow(e["a"], r, e["N"]) == 1:
            pow_ok += 1
            if minimal(e["a"], r, e["N"]):
                min_ok += 1
    return {
        "exact": float(np.mean(exact)),
        "bit_acc": float(np.mean(pred == Y)),
        "pow_rate": pow_ok / len(ex),
        "min_rate": min_ok / len(ex),
        "pred_r": [int(sum(int(pred[i, j]) << j for j in range(W)))
                   for i in range(len(ex))],
    }


def main() -> int:
    print("=" * 100)
    print("E142  THE LEARNED ORDER-FINDER")
    print("=" * 100)
    print(f"prereg {PREG.name}; w={W}, hidden={HIDDEN}, epochs={EPOCHS}")
    data = build_data()
    Ns = sorted({e["N"] for e in data})
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(Ns))
    n_train = int(0.8 * len(Ns))
    train_Ns = {Ns[i] for i in perm[:n_train]}
    train_ex = [e for e in data if e["N"] in train_Ns]
    test_ex = [e for e in data if e["N"] not in train_Ns]
    print(f"examples {len(data)}; N {len(Ns)}; train N {len(train_Ns)} "
          f"({len(train_ex)} ex); test N {len(Ns) - n_train} ({len(test_ex)} ex)")
    print(f"label exact: {sum(exact_label(e) for e in data)}/{len(data)}")

    Xtr = np.array([features(e) for e in train_ex])
    Ytr = np.array([labels(e) for e in train_ex])
    Xte = np.array([features(e) for e in test_ex])
    Yte = np.array([labels(e) for e in test_ex])

    params, hist, train_exact, train_bit, test_exact = train(Xtr, Ytr, Xte, Yte, SEED)
    res = evaluate(params, Xte, Yte, test_ex)
    print(f"true model: train_exact={train_exact:.3f} train_bit={train_bit:.3f} test_exact={test_exact:.3f} "
          f"bit_acc={res['bit_acc']:.3f} pow={res['pow_rate']:.3f} "
          f"min={res['min_rate']:.3f}")

    rng2 = np.random.default_rng(SEED + 1)
    Ynull = Ytr[rng2.permutation(len(Ytr))]
    params_n, hist_n, train_exact_n, train_bit_n, test_exact_n = train(Xtr, Ynull, Xte, Yte, SEED + 2)
    res_n = evaluate(params_n, Xte, Yte, test_ex)
    print(f"null model: train_exact={train_exact_n:.3f} train_bit={train_bit_n:.3f} test_exact={test_exact_n:.3f} "
          f"bit_acc={res_n['bit_acc']:.3f} pow={res_n['pow_rate']:.3f} "
          f"min={res_n['min_rate']:.3f}")

    checks = []
    checks.append(("C1 the labels are exact (pow and minimality)",
                   all(exact_label(e) for e in data)))
    checks.append(("C2 the shuffled-label model fits its training bits (train bit acc > 0.9)",
                   train_bit_n > 0.9))
    checks.append(("C3 the true-label held-out exact match is low (<= 0.05)",
                   res["exact"] <= 0.05))
    checks.append(("C4 the true-label held-out minimality/pow rate is low (<= 0.05)",
                   res["min_rate"] <= 0.05 and res["pow_rate"] <= 0.05))
    checks.append(("C5 the shuffled-label null held-out exact match is low (<= 0.05)",
                   res_n["exact"] <= 0.05))
    checks.append(("C6 the true model does not beat the null by more than 0.05",
                   res["exact"] - res_n["exact"] <= 0.05))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG), "seed": SEED, "w": W, "hidden": HIDDEN,
           "epochs": EPOCHS, "n_examples": len(data), "n_train": len(train_ex),
           "n_test": len(test_ex), "train_exact": train_exact, "train_bit": train_bit, "test_exact": test_exact,
           "true": res, "null": res_n, "null_train_exact": train_exact_n, "null_train_bit": train_bit_n, "null_test_exact": test_exact_n,
           "history_true": hist, "history_null": hist_n,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "note": "the model has capacity (the shuffled-label fit is high), but the "
                   "true-label held-out exact match is near zero; the learned family is "
                   "a memorization barrier, not a poly(log N) route.",
           "next_route": "the phase channel (Windows/Phenom) remains the only open line."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
