#!/usr/bin/env python3
"""
Direct-boundary test for the 20.11 .holo.

Question: can the .holo eigenbasis be built from public (N,a) without the
M = 2^(bits/2+2) grating?

The 20.11d report's own method column says:
  22 bits: evec[0]_tau=884_half-gcd
  30 bits: evec[0]_tau=192x5_gcd
  42+ bits: grating_ac / rust_gpu_tau

So the eigenvector route only worked when the sub-period was small. This
script tests the mechanism:

  1. faithful NumPy port of the 20.11d pipeline (evec primary, grating fallback)
  2. evec success vs r_p < L/2 (Nyquist bound of the fixed 2048 window)
  3. L-sweep: does the evec route start working when L > 2*r_p?
  4. M-sweep: the fallback needs M > 2*r_p, i.e. sqrt(N) samples
  5. direct boundary: Toeplitz covariance from the public autocorrelation alone,
     compared to the true windowed covariance and to a random subspace baseline

NumPy only. No torch.
"""
import json
import math
import random
import time
from math import gcd

import numpy as np

random.seed(20261128)


# ---------------------------------------------------------------------------
# number theory
# ---------------------------------------------------------------------------

def is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for _ in range(12):
        a = random.randrange(2, min(n - 1, 1_000_000))
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def semiprime(bits):
    while True:
        p = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if is_prime(p):
            break
    while True:
        q = random.getrandbits(bits // 2) | (1 << (bits // 2 - 1)) | 1
        if is_prime(q) and q != p:
            break
    return p * q, p, q


def factor_small(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order(a, p):
    if gcd(a, p) != 1:
        return None
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


# ---------------------------------------------------------------------------
# grating / observation / autocorrelation
# ---------------------------------------------------------------------------

def grating(a, N, M):
    g = np.empty(M, dtype=np.complex128)
    val = 1
    w = 2.0 * math.pi / N
    for i in range(M):
        ang = w * val
        g[i] = complex(math.cos(ang), math.sin(ang))
        val = (val * a) % N
    return g


def obs_matrix(g, L, stride):
    M = len(g)
    n = min(4096, (M - L) // stride)
    obs = np.empty((n, L), dtype=np.complex128)
    for i in range(n):
        obs[i] = g[i * stride:i * stride + L]
    return obs


def top_evecs(obs, k=8):
    """Right singular vectors = top eigenvectors of the centered covariance."""
    X = obs - obs.mean(axis=0, keepdims=True)
    _, _, Vh = np.linalg.svd(X, full_matrices=False)
    return Vh[:k].conj().T  # L x k


def try_factor(a, tau, N):
    if tau < 2:
        return None
    for cand in (tau, tau // 2 if tau % 2 == 0 else None):
        if cand and cand > 1:
            g = gcd(pow(a, cand, N) - 1, N)
            if 1 < g < N:
                return g, N // g
    g = gcd(pow(a, tau, N) + 1, N)
    if 1 < g < N:
        return g, N // g
    return None


def evec_period(evecs, a, N, L, n_evecs=8, n_peaks=4):
    """Faithful port of extract_sub_periods_from_eigenvectors."""
    for i in range(min(n_evecs, evecs.shape[1])):
        e = evecs[:, i]
        eac = np.fft.ifft(np.abs(np.fft.fft(e, n=2 * L)) ** 2).real[: L // 2]
        eac = eac / (eac[0] + 1e-30)
        idx = np.argsort(np.abs(eac[2:]))[-n_peaks:] + 2
        for tau in idx:
            tau = int(tau)
            f = try_factor(a, tau, N)
            if f:
                return f[0], f[1], tau, i, "evec"
            for m in (2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64):
                tm = tau * m
                if tm > L * 4:
                    break
                f = try_factor(a, tm, N)
                if f:
                    return f[0], f[1], tm, i, f"evec_x{m}"
    # deep search: top 2 peaks of top 2 evecs, multiples up to L*20
    for i in range(min(2, evecs.shape[1])):
        e = evecs[:, i]
        eac = np.fft.ifft(np.abs(np.fft.fft(e, n=2 * L)) ** 2).real[: L // 2]
        eac = eac / (eac[0] + 1e-30)
        idx = np.argsort(np.abs(eac[2:]))[-2:] + 2
        for tau in idx:
            tau = int(tau)
            for m in range(1, 2000):
                rc = tau * m
                if rc > L * 20:
                    break
                if pow(a, rc, N) == 1:
                    f = try_factor(a, rc, N)
                    if f:
                        return f[0], f[1], rc, i, f"evec_deep_x{m}"
    return None, None, None, None, "evec_fail"


def grating_period(g, a, N):
    """Faithful port of grating_period_search (the full-grating fallback)."""
    M = len(g)
    F = np.fft.fft(g)
    ac = np.fft.ifft(np.abs(F) ** 2).real
    ac = ac / (ac[0] + 1e-30)
    sr = min(M // 2, 100_000_000)
    if sr <= 2:
        return None, None, None, "ac_range_too_small"
    ac_abs = np.abs(ac[2:sr])
    noise = ac_abs.mean() * 2.0
    peaks = np.nonzero(ac_abs > noise)[0]
    if len(peaks) > 50:
        peaks = peaks[np.argsort(ac_abs[peaks])[-50:]]
    for p_idx in peaks:
        tau = int(p_idx) + 2
        f = try_factor(a, tau, N)
        if f:
            return f[0], f[1], tau, "grating_ac"
        for m in (2, 3, 4):
            tm = tau * m
            if tm < sr:
                f = try_factor(a, tm, N)
                if f:
                    return f[0], f[1], tm, f"grating_ac_x{m}"
    return None, None, None, "grating_ac_fail"


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def run_instance(bits, seed):
    random.seed(seed)
    N, p, q = semiprime(bits)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    rp, rq = order(a, p), order(a, q)
    min_r = min(rp, rq)
    M = 2 ** (bits // 2 + 2)
    L = 2048
    stride = L // 8

    g = grating(a, N, M)
    obs = obs_matrix(g, L, stride)
    evecs = top_evecs(obs, k=8)

    e1, e2, etau, eidx, emethod = evec_period(evecs, a, N, L)
    evec_ok = e1 is not None and {e1, e2} == {p, q}

    f1, f2, ftau, fmethod = grating_period(g, a, N)
    fallback_ok = f1 is not None and {f1, f2} == {p, q}

    # peak SNR at the true sub-period in the top eigenvector
    e = evecs[:, 0]
    eac = np.fft.ifft(np.abs(np.fft.fft(e, n=2 * L)) ** 2).real[: L // 2]
    eac = eac / (eac[0] + 1e-30)
    if min_r < L // 2:
        e_peak = float(abs(eac[min_r]))
        e_noise = float(np.mean(np.abs(eac[2:L // 2]))) + 1e-30
        e_snr = e_peak / e_noise
    else:
        e_snr = 0.0

    # top eigenvector peaks (artifact check)
    idx = np.argsort(np.abs(eac[2:]))[-5:] + 2

    return {
        "bits": bits, "seed": seed, "N": N, "p": p, "q": q, "a": a,
        "r_p": rp, "r_q": rq, "min_r": min_r,
        "M": M, "L": L, "L_half": L // 2,
        "min_r_lt_L_half": min_r < L // 2,
        "evec_ok": bool(evec_ok), "evec_tau": etau, "evec_idx": eidx,
        "evec_method": emethod,
        "fallback_ok": bool(fallback_ok), "fallback_tau": ftau,
        "fallback_method": fmethod,
        "evec_snr_at_min_r": e_snr,
        "top_evec_peaks": [(int(i), float(eac[int(i)])) for i in idx],
    }


def l_sweep(bits, seed, L_values):
    """Vary the window length on one instance; does evec succeed when L > 2*min_r?"""
    random.seed(seed)
    N, p, q = semiprime(bits)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    rp, rq = order(a, p), order(a, q)
    min_r = min(rp, rq)
    M = 2 ** (bits // 2 + 2)
    g = grating(a, N, M)
    rows = []
    for L in L_values:
        if L >= M:
            continue
        stride = max(1, L // 8)
        n = min(4096, (M - L) // stride)
        if n < 2:
            continue
        obs = obs_matrix(g, L, stride)
        evecs = top_evecs(obs, k=8)
        e1, e2, tau, idx, method = evec_period(evecs, a, N, L)
        ok = e1 is not None and {e1, e2} == {p, q}
        rows.append({
            "L": L, "n": n, "L_over_2minr": L / (2 * min_r),
            "ok": bool(ok), "tau": tau, "method": method,
        })
    return {"bits": bits, "seed": seed, "N": N, "p": p, "q": q,
            "min_r": min_r, "M": M, "rows": rows}


def m_sweep(bits, seed, M_values):
    """Vary the grating length; the fallback needs M > 2*min_r."""
    random.seed(seed)
    N, p, q = semiprime(bits)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    rp, rq = order(a, p), order(a, q)
    min_r = min(rp, rq)
    M_max = 2 ** (bits // 2 + 2)
    g = grating(a, N, M_max)
    rows = []
    for M in M_values:
        if M > M_max or M < 4:
            continue
        f1, f2, tau, method = grating_period(g[:M], a, N)
        ok = f1 is not None and {f1, f2} == {p, q}
        rows.append({
            "M": M, "M_over_2minr": M / (2 * min_r),
            "ok": bool(ok), "tau": tau, "method": method,
        })
    return {"bits": bits, "seed": seed, "N": N, "p": p, "q": q,
            "min_r": min_r, "M_max": M_max, "rows": rows}


def toeplitz_test(bits, seed, k=8):
    """Build the boundary from the public autocorrelation alone."""
    random.seed(seed)
    N, p, q = semiprime(bits)
    a = 2
    while gcd(a, N) != 1:
        a += 1
    M = 2 ** (bits // 2 + 2)
    L = 2048
    stride = L // 8
    g = grating(a, N, M)

    obs = obs_matrix(g, L, stride)
    evecs = top_evecs(obs, k=k)

    F = np.fft.fft(g)
    ac = np.fft.ifft(np.abs(F) ** 2).real / M
    mu = g.mean()
    idx = np.arange(L)
    lag = np.abs(idx[:, None] - idx[None, :])
    C_toep = ac[lag] - abs(mu) ** 2

    evals, evecs_toep = np.linalg.eigh(C_toep)
    evecs_toep = evecs_toep[:, ::-1][:, :k]

    # principal-angle overlap between the two k-dim subspaces
    s = np.linalg.svd(evecs.conj().T @ evecs_toep, compute_uv=False)
    overlap = float(np.mean(s))
    random_baseline = math.sqrt(k / L)

    e1, e2, tau, _, method = evec_period(evecs_toep, a, N, L)
    toep_ok = e1 is not None and {e1, e2} == {p, q}

    return {
        "bits": bits, "seed": seed, "N": N, "p": p, "q": q,
        "overlap": overlap, "random_baseline": random_baseline,
        "toep_ok": bool(toep_ok), "toep_tau": tau, "toep_method": method,
    }


def main():
    t_start = time.perf_counter()
    out = {}

    print("=" * 104)
    print("DIRECT .holo BOUNDARY TEST")
    print("=" * 104)

    # ---- 1. faithful pipeline ----
    print("\n[1] Faithful 20.11d pipeline: which route actually factors?")
    print(f"  {'bits':>5} {'seed':>5} {'r_p':>10} {'r_q':>10} {'min_r':>10} "
          f"{'<1024?':>7} {'evec':>6} {'evec_tau':>10} {'fallback':>9} {'fb_tau':>12}")
    print("  " + "-" * 100)
    rows = []
    for bits, seeds in ((22, (1, 2, 3)), (26, (1, 2, 3)), (30, (1, 2, 3)),
                        (34, (1, 2)), (38, (1,)), (42, (1,))):
        for seed in seeds:
            r = run_instance(bits, seed)
            rows.append(r)
            print(f"  {bits:>5} {seed:>5} {r['r_p']:>10,} {r['r_q']:>10,} "
                  f"{r['min_r']:>10,} {str(r['min_r_lt_L_half']):>7} "
                  f"{str(r['evec_ok']):>6} {str(r['evec_tau']):>10} "
                  f"{str(r['fallback_ok']):>9} {str(r['fallback_tau']):>12}")
    out["pipeline"] = rows

    # ---- 2. the mechanism ----
    print("\n[2] Mechanism: evec success vs r_p < L/2 = 1024")
    evec_rows = [r for r in rows if r["evec_ok"]]
    print(f"  evec successes: {len(evec_rows)}/{len(rows)}")
    for r in evec_rows:
        print(f"    bits={r['bits']} seed={r['seed']} r_p={r['r_p']} r_q={r['r_q']} "
              f"min_r={r['min_r']} (<1024: {r['min_r'] < 1024}) "
              f"tau={r['evec_tau']} method={r['evec_method']}")
    false_pos = [r for r in rows if r["evec_ok"] and not r["min_r_lt_L_half"]]
    print(f"  evec successes with min_r >= 1024: {len(false_pos)} "
          f"(should be 0 if the Nyquist bound is the mechanism)")
    out["evec_successes"] = len(evec_rows)
    out["evec_false_positives"] = len(false_pos)

    # ---- 3. L-sweep ----
    print("\n[3] L-sweep: does evec start working when L > 2*min_r?")
    # find an instance with min_r > 1024
    target = next((r for r in rows if r["min_r"] > 1024), None)
    if target:
        ls = l_sweep(target["bits"], target["seed"],
                     [1024, 2048, 4096, 8192, 16384])
        print(f"  instance bits={ls['bits']} seed={ls['seed']} "
              f"min_r={ls['min_r']} M={ls['M']:,}")
        print(f"  {'L':>8} {'L/(2min_r)':>12} {'evec_ok':>8} {'tau':>10} {'method':>14}")
        for x in ls["rows"]:
            print(f"  {x['L']:>8,} {x['L_over_2minr']:>12.2f} "
                  f"{str(x['ok']):>8} {str(x['tau']):>10} {x['method']:>14}")
        out["l_sweep"] = ls
    else:
        print("  no instance with min_r > 1024 in the sample")
        out["l_sweep"] = None

    # ---- 4. M-sweep ----
    print("\n[4] M-sweep: the grating fallback needs M > 2*min_r")
    if target:
        ms = m_sweep(target["bits"], target["seed"],
                     [1024, 2048, 4096, 8192, 16384, 32768, 65536])
        print(f"  instance bits={ms['bits']} seed={ms['seed']} "
              f"min_r={ms['min_r']} M_max={ms['M_max']:,}")
        print(f"  {'M':>10} {'M/(2min_r)':>12} {'fallback_ok':>12} {'tau':>12} {'method':>18}")
        for x in ms["rows"]:
            print(f"  {x['M']:>10,} {x['M_over_2minr']:>12.2f} "
                  f"{str(x['ok']):>12} {str(x['tau']):>12} {x['method']:>18}")
        out["m_sweep"] = ms
    else:
        out["m_sweep"] = None

    # ---- 5. direct boundary from public autocorrelation ----
    print("\n[5] Direct boundary: Toeplitz covariance from the public autocorrelation")
    print(f"  {'bits':>5} {'overlap':>10} {'random':>10} {'toep_ok':>8} {'method':>20}")
    print("  " + "-" * 60)
    toep_rows = []
    for bits in (22, 26, 30):
        t = toeplitz_test(bits, 1)
        toep_rows.append(t)
        print(f"  {bits:>5} {t['overlap']:>10.4f} {t['random_baseline']:>10.4f} "
              f"{str(t['toep_ok']):>8} {t['toep_method']:>20}")
    out["toeplitz"] = toep_rows

    # ---- 6. top eigenvector artifact ----
    print("\n[6] What the top eigenvector actually sees (first instance):")
    r0 = rows[0]
    print(f"  bits={r0['bits']} N={r0['N']} r_p={r0['r_p']} r_q={r0['r_q']}")
    print(f"  top |ac| peaks of evec[0]: "
          f"{[(i, round(v, 4)) for i, v in r0['top_evec_peaks']]}")
    print(f"  stride = L/8 = 256; L/2 = 1024")
    out["artifact"] = {"bits": r0["bits"], "peaks": r0["top_evec_peaks"]}

    out["elapsed_s"] = time.perf_counter() - t_start
    with open("/tmp/opencode/direct_boundary_results.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  total {out['elapsed_s']:.1f}s -> /tmp/opencode/direct_boundary_results.json")


if __name__ == "__main__":
    main()
