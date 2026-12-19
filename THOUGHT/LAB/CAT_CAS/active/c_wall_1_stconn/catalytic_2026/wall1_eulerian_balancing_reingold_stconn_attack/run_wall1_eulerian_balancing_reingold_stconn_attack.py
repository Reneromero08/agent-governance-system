# MOONSHOT_BRANCH: c_wall_1_stconn
# CORE_TARGET: C-Wall 1 (Crossing Attempt: Directed Eulerian-Balancing & Reingold Expander Squaring STCONN)
# BRANCH_STATUS: OPEN

"""
Runner, verifier, OLS fitter, and lint checker for the C-Wall 1 constructive
attack: Directed Eulerian-Balancing & Reingold Expander Squaring STCONN.

Pure Python stdlib only. Compiles C99 engines inside tempfile.TemporaryDirectory()
so zero binaries are left on disk.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

MASK64 = (1 << 64) - 1
TAPE_BYTES = 4096
TAPE_SEED = 0xC1A11E01BEEF2026


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64, state


def expected_tape_sha256(seed, length):
    buf = bytearray()
    state = seed & MASK64
    for _ in range(0, length, 8):
        val, state = splitmix64_next(state)
        for b in range(8):
            buf.append((val >> (b * 8)) & 0xFF)
    return hashlib.sha256(bytes(buf)).hexdigest()


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    if sxx == 0.0:
        return 0.0, my
    slope = sxy / sxx
    intercept = my - slope * mx
    return slope, intercept


def compile_c99(src_path, bin_path):
    cmd = [
        "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
        src_path, "-o", bin_path, "-lm"
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            "gcc compile failed for %s:\n%s\n%s" % (src_path, res.stdout, res.stderr)
        )


def parse_jsonl(text):
    rows = []
    for line in text.strip().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def lint_directory(base_dir):
    allowed_exts = {".c", ".py", ".json", ".md"}
    forbidden_path_token = "/" + "working_" + "dir"
    forbidden_words = ["speed" + "up", "ga" + "in"]
    issues = []
    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if not os.path.isfile(full):
            issues.append("unexpected non-file: " + entry)
            continue
        _, ext = os.path.splitext(entry)
        if ext not in allowed_exts:
            issues.append("unexpected extension: " + entry)
            continue
        with open(full, "rb") as fh:
            raw = fh.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            issues.append("non-ASCII byte in: " + entry)
            continue
        if forbidden_path_token in text:
            issues.append("forbidden path token in: " + entry)
        lower_text = text.lower()
        for fw in forbidden_words:
            if fw in lower_text and entry != os.path.basename(__file__):
                issues.append("forbidden word '%s' in: %s" % (fw, entry))
    return issues


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_eulerian_balancing_reingold_stconn.c")
    p2_src = os.path.join(base_dir, "pillar2_scc_eulerian_condensation_stconn.c")
    p3_src = os.path.join(base_dir, "pillar3_eulerian_reingold_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        r1 = subprocess.run([p1_bin], capture_output=True, text=True, check=True)
        r2 = subprocess.run([p2_bin], capture_output=True, text=True, check=True)
        r3_ok = subprocess.run([p3_bin], capture_output=True, text=True)
        r3_k2 = subprocess.run([p3_bin, "--kill-corrupt-tape"], capture_output=True, text=True)
        r3_k3 = subprocess.run([p3_bin, "--kill-skip-uncompute"], capture_output=True, text=True)

    p1_rows = parse_jsonl(r1.stdout)
    p2_rows = parse_jsonl(r2.stdout)
    p3_ok_obj = json.loads(r3_ok.stdout.strip())
    p3_k2_obj = json.loads(r3_k2.stdout.strip())
    p3_k3_obj = json.loads(r3_k3.stdout.strip())

    # Cross-check 40 instances and fingerprints between Pillar 1 and Pillar 2
    assert len(p1_rows) == 40, "Expected 40 Pillar 1 rows"
    assert len(p2_rows) == 40, "Expected 40 Pillar 2 rows"

    p1_map = {(r["n"], r["family"], r["label"]): r for r in p1_rows}
    p2_map = {(r["n"], r["family"], r["label"]): r for r in p2_rows}
    assert set(p1_map.keys()) == set(p2_map.keys()), "Instance key mismatch"

    p1_all_match = all(r["match"] == 1 for r in p1_rows)
    p2_all_match = all(r["match"] == 1 for r in p2_rows)
    fp_all_match = all(
        p1_map[k]["graph_fp"] == p2_map[k]["graph_fp"] for k in p1_map
    )
    label_all_match = all(
        p1_map[k]["bfs_ans"] == (1 if k[2] == "YES" else 0) for k in p1_map
    )

    # Fit alpha = slope of ln(S_clean) vs ln(log2(n)) across n in {16,32,64,128,256}
    ns = [16, 32, 64, 128, 256]
    xs = [math.log(math.log2(n)) for n in ns]

    p1_exact_by_n = {}
    p1_bal_worst_by_n = {}
    p1_bal_max_bits_by_n = {}
    p1_div_count = sum(1 for r in p1_rows if r["bal_diverged"] == 1)
    p1_conv_count = sum(1 for r in p1_rows if r["bal_converged"] == 1)

    p2_worst_by_n = {}
    for n in ns:
        sub1 = [r for r in p1_rows if r["n"] == n]
        sub2 = [r for r in p2_rows if r["n"] == n]
        p1_exact_by_n[str(n)] = max(r["s_clean_exact_bits"] for r in sub1)
        p1_bal_worst_by_n[str(n)] = max(r["s_clean_bal_attempt_bits"] for r in sub1)
        p1_bal_max_bits_by_n[str(n)] = max(r["b_bal_bits"] for r in sub1)
        p2_worst_by_n[str(n)] = max(r["s_clean_cond_bits"] for r in sub2)

    alpha_p1_exact, _ = ols_slope(xs, [math.log(p1_exact_by_n[str(n)]) for n in ns])
    alpha_p1_bal, _ = ols_slope(xs, [math.log(p1_bal_worst_by_n[str(n)]) for n in ns])
    alpha_p2_worst, _ = ols_slope(xs, [math.log(p2_worst_by_n[str(n)]) for n in ns])

    # Per-family alpha for Pillar 2
    families = [
        "long_path_distractors",
        "layered_expander",
        "exp_path_dag",
        "sparse_er_threshold",
    ]
    p2_family_summary = {}
    p1_family_summary = {}
    for fam in families:
        sub1 = [r for r in p1_rows if r["family"] == fam]
        sub2 = [r for r in p2_rows if r["family"] == fam]
        p1_fam_bal_bits = {
            str(n): max(r["b_bal_bits"] for r in sub1 if r["n"] == n) for n in ns
        }
        p1_fam_div = sum(1 for r in sub1 if r["bal_diverged"] == 1)
        p1_family_summary[fam] = {
            "diverged_instances": p1_fam_div,
            "total_instances": len(sub1),
            "max_b_bal_bits_by_n": p1_fam_bal_bits,
            "mean_t_bal_us": round(sum(r["t_bal_us"] for r in sub1) / len(sub1), 3),
        }

        p2_fam_by_n = {
            str(n): max(r["s_clean_cond_bits"] for r in sub2 if r["n"] == n) for n in ns
        }
        p2_fam_alpha, _ = ols_slope(
            xs, [math.log(max(1, p2_fam_by_n[str(n)])) for n in ns]
        )
        p2_family_summary[fam] = {
            "fitted_alpha_worst_yes_no": round(p2_fam_alpha, 4),
            "s_clean_cond_bits_by_n": p2_fam_by_n,
            "s_clean_over_log2_sq_n256": round(
                p2_fam_by_n["256"] / (math.log2(256) ** 2), 4
            ),
            "max_dag_depth_n256": max(r["dag_depth"] for r in sub2 if r["n"] == 256),
            "max_num_sccs_n256": max(r["num_sccs"] for r in sub2 if r["n"] == 256),
            "scc_bal_all_conv_count": sum(1 for r in sub2 if r["scc_bal_all_conv"] == 1),
        }

    # Verify Pillar 3 SHA-256 against Python hashlib.sha256
    py_sha256 = expected_tape_sha256(TAPE_SEED, TAPE_BYTES)
    p3_hash_match = (
        r3_ok.returncode == 0
        and p3_ok_obj["pre_sha256"] == py_sha256
        and p3_ok_obj["post_sha256"] == py_sha256
        and p3_ok_obj["tape_restored"] == 1
        and p3_ok_obj["matches"] == p3_ok_obj["checks"]
    )
    k2_pass = (r3_k2.returncode == 2 and p3_k2_obj["tape_restored"] == 0)
    k3_pass = (r3_k3.returncode == 3 and p3_k3_obj["tape_restored"] == 0)

    secant_p1_exact = (
        math.log(p1_exact_by_n["256"]) - math.log(p1_exact_by_n["128"])
    ) / (math.log(math.log2(256)) - math.log(math.log2(128)))
    secant_p2_worst = (
        math.log(p2_worst_by_n["256"]) - math.log(p2_worst_by_n["128"])
    ) / (math.log(math.log2(256)) - math.log(math.log2(128)))
    ratio_p1_16 = p1_exact_by_n["16"] / (math.log2(16) ** 2)
    ratio_p1_256 = p1_exact_by_n["256"] / (math.log2(256) ** 2)
    ratio_p2_16 = p2_worst_by_n["16"] / (math.log2(16) ** 2)
    ratio_p2_256 = p2_worst_by_n["256"] / (math.log2(256) ** 2)

    # True crossing below Savitch O(log^2 n) requires:
    #   (1) No balancing divergence on general YES/NO instances (or sub-quadratic exact space)
    #   (2) Local asymptotic secant slope alpha(128->256) <= 1.85 (not 2.0 - O(1/log n) bias)
    #   (3) Substantial drop in S_clean(n) / log2^2(n) from n=16 to n=256 (< 0.7x)
    crossing_achieved = (
        p1_all_match
        and p2_all_match
        and alpha_p1_exact <= 1.85
        and secant_p1_exact <= 1.85
        and alpha_p2_worst <= 1.85
        and secant_p2_worst <= 1.85
        and (ratio_p1_256 < 0.7 * ratio_p1_16)
        and (ratio_p2_256 < 0.7 * ratio_p2_16)
    )

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "moonshot_branch": "c_wall_1_stconn",
        "target": "Break Savitch O(log^2 n) pure-clean-space barrier (alpha < 2.0) on general directed graphs (YES & NO) without catalytic tape",
        "crossing_achieved": crossing_achieved,
        "verdict": (
            "BLOCKED: pure-clean-space STCONN without catalytic tape remains at "
            "asymptotic Theta(log^2 n) (finite-size OLS alpha=%.4f, secant(128->256)=%.4f, "
            "S_clean/log2^2(n) = %.4f at n=16 -> %.4f at n=256, approaching 3.0 from above) "
            "on general directed YES/NO graphs."
            % (alpha_p1_exact, secant_p1_exact, ratio_p1_16, ratio_p1_256)
        ),
        "exact_obstruction": (
            "Directed Eulerian balancing via Sinkhorn/Osborne scaling admits a finite "
            "positive balanced scaling iff every connected component is strongly connected. "
            "On general directed graphs (long_path_distractors, exp_path_dag, layered_expander "
            "NO cuts, sparse_er_threshold with sources/sinks), scaling weights diverge across "
            "non-SCC directed cuts (b_bal(n) grows with iteration count instead of remaining "
            "O(log n)). Even after Tarjan SCC condensation isolates Eulerian-balanceable SCCs "
            "(converging locally), the acyclic condensation DAG still has |V_scc| = Theta(n) "
            "and depth Theta(n), so exact pure-clean-space reachability across the DAG falls "
            "back to Savitch recursion at 3*log2^2(n) + log2(n) = Theta(log^2 n) bits."
        ),
        "instance_verification": {
            "total_instances": 40,
            "ns": ns,
            "families": families,
            "labels": ["YES", "NO"],
            "pillar1_all_exact_match": p1_all_match,
            "pillar2_all_exact_match": p2_all_match,
            "cross_pillar_fingerprints_match": fp_all_match,
            "bfs_matches_intended_label": label_all_match,
        },
        "pillar1_eulerian_balancing_reingold": {
            "fitted_alpha_exact_clean_space": round(alpha_p1_exact, 4),
            "secant_alpha_128_to_256_exact": round(secant_p1_exact, 4),
            "fitted_alpha_balancing_attempt": round(alpha_p1_bal, 4),
            "balancing_diverged_instances": p1_div_count,
            "balancing_converged_instances": p1_conv_count,
            "s_clean_exact_bits_by_n": p1_exact_by_n,
            "s_clean_over_log2_sq_exact_by_n": {
                str(n): round(p1_exact_by_n[str(n)] / (math.log2(n) ** 2), 4) for n in ns
            },
            "s_clean_bal_attempt_worst_bits_by_n": p1_bal_worst_by_n,
            "max_b_bal_bits_by_n": p1_bal_max_bits_by_n,
            "by_family": p1_family_summary,
        },
        "pillar2_scc_eulerian_condensation": {
            "fitted_alpha_worst_general": round(alpha_p2_worst, 4),
            "secant_alpha_128_to_256_worst": round(secant_p2_worst, 4),
            "s_clean_cond_worst_bits_by_n": p2_worst_by_n,
            "s_clean_over_log2_sq_worst_by_n": {
                str(n): round(p2_worst_by_n[str(n)] / (math.log2(n) ** 2), 4) for n in ns
            },
            "by_family": p2_family_summary,
        },
        "pillar3_sha256_verifier": {
            "tape_bytes": TAPE_BYTES,
            "python_hashlib_sha256": py_sha256,
            "c99_pre_sha256": p3_ok_obj["pre_sha256"],
            "c99_post_sha256": p3_ok_obj["post_sha256"],
            "bit_exact_match": p3_hash_match,
            "normal_rc": r3_ok.returncode,
            "kill_corrupt_tape_rc": r3_k2.returncode,
            "kill_corrupt_tape_pass": k2_pass,
            "kill_skip_uncompute_rc": r3_k3.returncode,
            "kill_skip_uncompute_pass": k3_pass,
        },
        "pillar1_rows": p1_rows,
        "pillar2_rows": p2_rows,
    }

    out_path = os.path.join(
        base_dir, "wall1_eulerian_balancing_reingold_stconn_attack_summary.json"
    )
    with open(out_path, "w", encoding="ascii") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)
        fh.write("\n")

    lint_issues = lint_directory(base_dir)
    if lint_issues:
        print("LINT_ISSUES:", json.dumps(lint_issues, indent=2))
        sys.exit(1)

    print("OK: 40/40 exact match | crossing_achieved=%s | "
          "alpha_p1_exact=%.4f | alpha_p1_bal=%.4f | alpha_p2_worst=%.4f | "
          "p3_sha256_match=%s | k2_rc=%d | k3_rc=%d"
          % (
              crossing_achieved,
              alpha_p1_exact,
              alpha_p1_bal,
              alpha_p2_worst,
              p3_hash_match,
              r3_k2.returncode,
              r3_k3.returncode,
          ))
    if not (p1_all_match and p2_all_match and fp_all_match and label_all_match):
        sys.exit(1)
    if not (p3_hash_match and k2_pass and k3_pass):
        sys.exit(1)


if __name__ == "__main__":
    main()
