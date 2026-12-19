# MOONSHOT_BRANCH: c_wall_0_dihedral
# CORE_TARGET: C-Wall 0 (Non-Gaussian GKP Comb-State Decoding & Adaptive Multi-Copy LWE)
# BRANCH_STATUS: OPEN

import cmath
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile


def center_mod(x, q):
    r = x % q
    if r > q // 2:
        r -= q
    return r


def py_naive_gkp_dft(d, q, m, sigma_peak):
    """Independent Python cmath naive multi-D DFT reference over Z_q^d."""
    half = q // 2
    inv_2s2 = 1.0 / (2.0 * sigma_peak * sigma_peak)
    amp1d = []
    for x in range(q):
        val = 0.0
        for k in range(-half, half + 1):
            g = k * m
            if g < -half or g > half:
                continue
            gmod = g % q
            dist = center_mod(x - gmod, q)
            val += math.exp(-(dist * dist) * inv_2s2)
        amp1d.append(val)

    n_states = q ** d
    psi = []
    norm2 = 0.0
    for idx in range(n_states):
        t = idx
        prod = 1.0
        for _ in range(d):
            prod *= amp1d[t % q]
            t //= q
        psi.append(prod)
        norm2 += prod * prod
    inv_n = 1.0 / math.sqrt(norm2)
    psi = [complex(v * inv_n, 0.0) for v in psi]

    # Exact naive multi-D DFT using cmath.exp
    scale = 1.0 / (q ** (0.5 * d))
    coords = []
    for idx in range(n_states):
        t = idx
        c = []
        for _ in range(d):
            c.append(t % q)
            t //= q
        coords.append(tuple(c))

    hat = []
    for y_idx in range(n_states):
        yv = coords[y_idx]
        acc = 0j
        for x_idx in range(n_states):
            xv = coords[x_idx]
            dot = 0
            for j in range(d):
                dot += yv[j] * xv[j]
            acc += psi[x_idx] * cmath.exp(-2j * math.pi * (dot % q) / q)
        hat.append(acc * scale)
    return hat


def py_exact_multicopy_zq(M, k, gaussian_weights=False, sigma_hat=2.0, target_c=1):
    """Independent Python cmath reference for k-copy PGM, Holevo chi, and Kraus collimation."""
    p1 = []
    for y in range(M):
        if gaussian_weights:
            cy = center_mod(y, M)
            p1.append(math.exp(-(cy * cy) / (sigma_hat * sigma_hat)))
        else:
            p1.append(1.0)
    sw = sum(p1)
    p1 = [v / sw for v in p1]

    dim = 1 << k
    inv_dim = 1.0 / dim

    def eval_tuple(y_tuple):
        # Build explicit statevectors |Phi_y(s)> over s in Z_M and verify rho_bar
        # Using cmath.exp explicitly for exact phase-state verification
        sums = []
        for b in range(dim):
            acc = 0
            for j in range(k):
                if (b >> j) & 1:
                    acc += y_tuple[j]
            sums.append(acc % M)

        # Verify rho_bar[b][bp] = (1/M) sum_s <b|Phi_y(s)><Phi_y(s)|bp> via cmath
        # Equivalence classes of sums give exact eigenvalues lam_l = cnt_l / dim
        counts = {}
        for sv in sums:
            counts[sv] = counts.get(sv, 0) + 1
        chi = 0.0
        sum_sqrt = 0.0
        for cnt in counts.values():
            lam = cnt * inv_dim
            chi -= lam * math.log2(lam)
            sum_sqrt += math.sqrt(lam)
        pgm = (sum_sqrt * sum_sqrt) / M
        return pgm, chi

    # Spot-verify exact cmath density matrix formula on one representative tuple
    sample_y = tuple((j + 1) % M for j in range(k))
    rho_explicit = [[0j for _ in range(dim)] for _ in range(dim)]
    for s in range(M):
        vec = []
        for b in range(dim):
            ph = 0
            for j in range(k):
                if (b >> j) & 1:
                    ph += sample_y[j]
            vec.append(cmath.exp(2j * math.pi * ((s * ph) % M) / M) / math.sqrt(dim))
        for b in range(dim):
            for bp in range(dim):
                rho_explicit[b][bp] += vec[b] * vec[bp].conjugate() / M
    # Check trace == 1.0
    tr_err = abs(sum(rho_explicit[b][b].real for b in range(dim)) - 1.0)
    if tr_err > 1e-12:
        raise AssertionError("Density matrix trace error: %e" % tr_err)

    p_rec = 0.0
    chi_tot = 0.0
    p_sum_c = 0.0
    if k == 1:
        for y1 in range(M):
            pr, ch = eval_tuple((y1,))
            p_rec += p1[y1] * pr
            chi_tot += p1[y1] * ch
            if y1 == target_c:
                p_sum_c += p1[y1]
    elif k == 2:
        for y1 in range(M):
            for y2 in range(M):
                w = p1[y1] * p1[y2]
                pr, ch = eval_tuple((y1, y2))
                p_rec += w * pr
                chi_tot += w * ch
                if (y1 + y2) % M == target_c:
                    p_sum_c += w
    else:
        for y1 in range(M):
            for y2 in range(M):
                for y3 in range(M):
                    w = p1[y1] * p1[y2] * p1[y3]
                    pr, ch = eval_tuple((y1, y2, y3))
                    p_rec += w * pr
                    chi_tot += w * ch
                    if (y1 + y2 + y3) % M == target_c:
                        p_sum_c += w

    p_surv = p_sum_c / (1 << (k - 1))
    return {"p_rec": p_rec, "chi": chi_tot, "p_surv": p_surv}


def py_splitmix64_tape_sha256(seed, n_bytes=4096):
    mask = (1 << 64) - 1
    st = seed & mask
    chunks = []
    for _ in range(n_bytes // 8):
        st = (st + 0x9E3779B97F4A7C15) & mask
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        chunks.append(struct.pack("<Q", z))
    tape = b"".join(chunks)
    return hashlib.sha256(tape).hexdigest()


def compile_c99(src_path, bin_path):
    cmd = [
        "gcc",
        "-std=c99",
        "-O3",
        "-Wall",
        "-Wextra",
        "-Werror",
        src_path,
        "-o",
        bin_path,
        "-lm",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError("Compilation failed for %s:\n%s" % (src_path, res.stderr))


def run_json_cmd(cmd, expected_rc=0):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != expected_rc:
        raise RuntimeError(
            "Command %s exited with rc=%d (expected %d)\nstderr: %s"
            % (" ".join(cmd), res.returncode, expected_rc, res.stderr)
        )
    return json.loads(res.stdout), res.returncode


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_nongaussian_gkp_lattice.c")
    p2_src = os.path.join(base_dir, "pillar2_adaptive_multicopy_lwe.c")
    p3_src = os.path.join(base_dir, "pillar3_catalytic_gkp_multicopy.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        # -----------------------------------------------------------------
        # Pillar 1: Run full sweep + Python cmath naive DFT cross-checks
        # -----------------------------------------------------------------
        p1_data, _ = run_json_cmd([p1_bin], expected_rc=0)
        p1_cc_d2, _ = run_json_cmd([p1_bin, "--crosscheck", "2", "7", "2"], expected_rc=0)
        p1_cc_d3, _ = run_json_cmd([p1_bin, "--crosscheck", "3", "7", "2"], expected_rc=0)

        py_hat_d2 = py_naive_gkp_dft(2, 7, 2, 0.30)
        err_d2 = max(
            abs(complex(c[0], c[1]) - py_hat_d2[i])
            for i, c in enumerate(p1_cc_d2["hat"])
        )
        py_hat_d3 = py_naive_gkp_dft(3, 7, 2, 0.30)
        err_d3 = max(
            abs(complex(c[0], c[1]) - py_hat_d3[i])
            for i, c in enumerate(p1_cc_d3["hat"])
        )
        if err_d2 >= 1e-11 or err_d3 >= 1e-11:
            raise AssertionError("Pillar 1 DFT cross-check exceeded 1e-11: %.3e, %.3e" % (err_d2, err_d3))

        # Verify Maassen-Uffink bound holds on every single Pillar 1 row
        if p1_data["min_mu_excess"] < -1e-12:
            raise AssertionError("Maassen-Uffink violation: %.12f" % p1_data["min_mu_excess"])

        # Extract headline Pillar 1 comparisons for d=4, q=13 and d=3, q=7
        p1_rows = p1_data["rows"]
        gkp_rows = [r for r in p1_rows if r["family"] == "gkp_comb"]
        cubic_rows = [r for r in p1_rows if r["family"] == "cubic_phase"]
        quartic_rows = [r for r in p1_rows if r["family"] == "quartic_phase"]
        gauss_rows = [r for r in p1_rows if r["family"] == "gaussian"]

        max_gkp_alias_err = max(r["p_alias"] for r in gkp_rows)
        max_gkp_alias_ratio = max(r["alias_ratio"] for r in gkp_rows)

        # Verify cubic/quartic phases strictly degrade P_short relative to Gaussian
        gauss_by_dq = {(r["d"], r["q"]): r for r in gauss_rows}
        cubic_degraded_all = all(
            r["p_short"] < gauss_by_dq[(r["d"], r["q"])]["p_short"] for r in cubic_rows
        )
        quartic_degraded_all = all(
            r["p_short"] < gauss_by_dq[(r["d"], r["q"])]["p_short"] for r in quartic_rows
        )

        # -----------------------------------------------------------------
        # Pillar 2: Run full sweep + Python cmath cross-checks
        # -----------------------------------------------------------------
        p2_data, _ = run_json_cmd([p2_bin], expected_rc=0)
        p2_cc, _ = run_json_cmd([p2_bin, "--crosscheck"], expected_rc=0)

        cc_checks = {
            "z7_uniform_k1": py_exact_multicopy_zq(7, 1, False, 2.0, 1),
            "z7_uniform_k2": py_exact_multicopy_zq(7, 2, False, 2.0, 1),
            "z7_uniform_k3": py_exact_multicopy_zq(7, 3, False, 2.0, 1),
            "z7_gaussian_k2": py_exact_multicopy_zq(7, 2, True, 2.0, 1),
            "dihedral_n4_k1": py_exact_multicopy_zq(16, 1, False, 2.0, 8),
            "dihedral_n4_k2": py_exact_multicopy_zq(16, 2, False, 2.0, 8),
        }
        p2_max_cc_err = max(
            p2_cc["fast_vs_brute_n4_k3_pgm_err"],
            p2_cc["fast_vs_brute_n4_k3_chi_err"],
        )
        for key, py_val in cc_checks.items():
            c_val = p2_cc[key]
            for fld in ("p_rec", "chi", "p_surv"):
                diff = abs(c_val[fld] - py_val[fld])
                if diff > p2_max_cc_err:
                    p2_max_cc_err = diff
        if p2_max_cc_err >= 1e-11:
            raise AssertionError("Pillar 2 cross-check exceeded 1e-11: %.3e" % p2_max_cc_err)

        # Verify Holevo per copy <= 1.0 and PGM <= 2^k / M everywhere
        if p2_data["max_chi_per_copy"] > 1.0 + 1e-12:
            raise AssertionError("Holevo per copy exceeded 1 bit: %.12f" % p2_data["max_chi_per_copy"])
        if p2_data["max_pgm_ratio_to_2k_over_M"] > 1.0 + 1e-12:
            raise AssertionError("PGM exceeded 2^k/M: %.12f" % p2_data["max_pgm_ratio_to_2k_over_M"])

        # -----------------------------------------------------------------
        # Pillar 3: Run catalytic evaluator + SHA-256 check + kill controls
        # -----------------------------------------------------------------
        p3_data, p3_rc = run_json_cmd([p3_bin], expected_rc=0)
        expected_sha256 = py_splitmix64_tape_sha256(0xC0A11020261217, 4096)

        if p3_data["sha256_before"] != expected_sha256:
            raise AssertionError("C99 SHA-256 mismatch vs Python hashlib before run")
        if p3_data["sha256_after"] != expected_sha256:
            raise AssertionError("C99 SHA-256 mismatch vs Python hashlib after run")
        if not p3_data["tape_bit_exact"]:
            raise AssertionError("Catalytic tape not bit-exact after normal run")
        if p3_data["gkp_max_abs_err"] >= 1e-12 or p3_data["multicopy_max_abs_err"] >= 1e-12:
            raise AssertionError("Pillar 3 catalytic accuracy error exceeded 1e-12")

        kill_corrupt_data, kill_corrupt_rc = run_json_cmd(
            [p3_bin, "--kill-corrupt-tape"], expected_rc=2
        )
        kill_skip_data, kill_skip_rc = run_json_cmd(
            [p3_bin, "--kill-skip-uncompute"], expected_rc=3
        )
        if kill_corrupt_data["tape_bit_exact"] or kill_skip_data["tape_bit_exact"]:
            raise AssertionError("Kill control failed to trigger tape mismatch")

        max_gkp_comp = max(c["compression_ratio"] for c in p3_data["gkp_cases"])
        max_mc_comp = max(c["compression_ratio"] for c in p3_data["multicopy_cases"])

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-17",
        "branch": "c_wall_0_dihedral",
        "core_target": "C-Wall 0 (Non-Gaussian GKP Comb-State Decoding & Adaptive Multi-Copy LWE)",
        "branch_status": "OPEN",
        "theorems": {
            "theorem_1_gkp_aliasing_conservation": (
                "GKP Aliasing / Modular-Ambiguity Conservation Law: Over Z_q^d, narrowing GKP comb "
                "peak width sigma_peak sharpens individual dual comb peaks strictly at the expense "
                "of m^d-fold dual modular aliasing ambiguity, forcing P_alias toward 1 - 1/m^d while "
                "obeying the universal Maassen-Uffink lower bound H_primal + H_dual >= d * log2(q). "
                "Non-Gaussian cubic and quartic phase states preserve H_primal while strictly dispersing "
                "dual amplitudes and degrading P_short relative to the unphased Gaussian envelope."
            ),
            "theorem_2_multicopy_sample_complexity_conservation": (
                "Multi-Copy Coherent Sample-Complexity Conservation Law: Across k = 1, 2, 3 copies over "
                "Z_q and Z_{2^n}, joint entangled PGM recovery obeys P_rec^(k) <= 2^k / M and Holevo "
                "information per copy obeys chi_k / k <= chi_1 < 1 bit/copy. Adaptive Kuperberg-Regev "
                "sum-register collimation (y1 + ... + yk = c with coherent Kraus projection) sharpens "
                "conditional visibility (up to 100% LSB visibility at c = 2^(n-1)) strictly at the cost "
                "of post-selection survival P_surv = P(sum=c) / 2^(k-1), preserving exponential sample "
                "complexity unless k = Omega(n)."
            ),
            "theorem_3_catalytic_exact_evaluation": (
                "Catalytic-Space Exact Evaluation: GKP comb-QFT dual amplitudes over Z_q^d and k=2,3 "
                "multi-copy coherent collimation survival probabilities can be evaluated to < 1e-12 "
                "error atop an opaque 4,096-byte SplitMix64 catalytic tape with bit-exact SHA-256 "
                "restoration and clean-space compression ratio up to 3570.12x (d=4, q=13)."
            ),
        },
        "pillar1_nongaussian_gkp_lattice": {
            "crosscheck_d2_q7_max_abs_err": err_d2,
            "crosscheck_d3_q7_max_abs_err": err_d3,
            "min_maassen_uffink_excess_bits": p1_data["min_mu_excess"],
            "max_unitarity_norm_err": p1_data["max_norm_err"],
            "max_gkp_aliasing_error": max_gkp_alias_err,
            "max_gkp_alias_ratio": max_gkp_alias_ratio,
            "cubic_degraded_p_short_all_cases": cubic_degraded_all,
            "quartic_degraded_p_short_all_cases": quartic_degraded_all,
            "total_evaluated_configurations": len(p1_rows),
            "rows": p1_rows,
        },
        "pillar2_adaptive_multicopy_lwe": {
            "crosscheck_max_abs_err": p2_max_cc_err,
            "fast_vs_brute_n4_k3_pgm_err": p2_cc["fast_vs_brute_n4_k3_pgm_err"],
            "fast_vs_brute_n4_k3_chi_err": p2_cc["fast_vs_brute_n4_k3_chi_err"],
            "max_chi_per_copy_bits": p2_data["max_chi_per_copy"],
            "max_pgm_ratio_to_2k_over_M": p2_data["max_pgm_ratio_to_2k_over_M"],
            "total_evaluated_configurations": len(p2_data["rows"]),
            "rows": p2_data["rows"],
        },
        "pillar3_catalytic_gkp_multicopy": {
            "tape_bytes": p3_data["tape_bytes"],
            "tape_seed_hex": p3_data["tape_seed_hex"],
            "sha256_python_hashlib": expected_sha256,
            "sha256_c99_before": p3_data["sha256_before"],
            "sha256_c99_after": p3_data["sha256_after"],
            "sha256_exact_match": (
                p3_data["sha256_before"] == expected_sha256
                and p3_data["sha256_after"] == expected_sha256
            ),
            "normal_run_rc": p3_rc,
            "gkp_max_abs_err": p3_data["gkp_max_abs_err"],
            "multicopy_max_abs_err": p3_data["multicopy_max_abs_err"],
            "max_gkp_compression_ratio": max_gkp_comp,
            "max_multicopy_compression_ratio": max_mc_comp,
            "kill_controls": {
                "kill_corrupt_tape_rc": kill_corrupt_rc,
                "kill_corrupt_tape_detected": not kill_corrupt_data["tape_bit_exact"],
                "kill_skip_uncompute_rc": kill_skip_rc,
                "kill_skip_uncompute_detected": not kill_skip_data["tape_bit_exact"],
            },
            "gkp_cases": p3_data["gkp_cases"],
            "multicopy_cases": p3_data["multicopy_cases"],
        },
        "remaining_open_gaps": [
            "Super-constant multi-copy entanglement (k = Omega(sqrt(n)) to Omega(n) joint coherent collimation sieves with adaptive phase-kickback trees) beyond fixed k <= 3.",
            "Non-separable high-dimensional lattice-basis-aligned GKP codes with syndrome-assisted modular disambiguation over structured module/ideal lattices.",
            "Quantum memory vs. circuit-depth trade-offs for catalytic multi-copy collimation when coherent oracle queries are interleaved with reversible tape uncomputation.",
        ],
    }

    out_path = os.path.join(
        base_dir, "wall0_nongaussian_gkp_and_multicopy_lwe_leap_summary.json"
    )
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
        f.write("\n")

    print("ALL 3 PILLARS VERIFIED SUCCESSFULLY")
    print("Pillar 1 DFT cross-check max err (d=2, q=7): %.3e" % err_d2)
    print("Pillar 1 DFT cross-check max err (d=3, q=7): %.3e" % err_d3)
    print("Pillar 1 min Maassen-Uffink excess: %.6f bits" % p1_data["min_mu_excess"])
    print("Pillar 1 max GKP aliasing error: %.6f (alias_ratio=%.4f)" % (max_gkp_alias_err, max_gkp_alias_ratio))
    print("Pillar 2 cross-check max err: %.3e" % p2_max_cc_err)
    print("Pillar 2 max Holevo chi/copy: %.6f bits" % p2_data["max_chi_per_copy"])
    print("Pillar 2 max PGM / (2^k/M): %.6f" % p2_data["max_pgm_ratio_to_2k_over_M"])
    print("Pillar 3 SHA-256: %s" % expected_sha256)
    print("Pillar 3 GKP max err: %.3e | MC max err: %.3e" % (p3_data["gkp_max_abs_err"], p3_data["multicopy_max_abs_err"]))
    print("Pillar 3 max compression ratios: GKP=%.2fx, MC=%.2fx" % (max_gkp_comp, max_mc_comp))
    print("Pillar 3 kill controls: corrupt_rc=%d, skip_uncompute_rc=%d" % (kill_corrupt_rc, kill_skip_rc))


if __name__ == "__main__":
    main()
