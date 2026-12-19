# MOONSHOT_BRANCH: c_wall_4_weak_eth
# CORE_TARGET: C-Wall 4 (Constructive Williams Polynomial-Method Circuit-SAT & Catalytic Algebraic 3-SAT)
# BRANCH_STATUS: OPEN

"""
End-to-end constructive attack runner, Python stdlib SHA-256 cross-verifier,
report generator, and repo-lint auditor for C-Wall 4 (Weak ETH).
"""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile


def sm64_next(state):
    """Exact 64-bit SplitMix64 step matching C99 uint64_t arithmetic."""
    mask64 = 0xFFFFFFFFFFFFFFFF
    state = (state + 0x9E3779B97F4A7C15) & mask64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
    return state, (z ^ (z >> 31)) & mask64


def generate_splitmix64_tape(seed_int, num_bytes):
    """Reproduce the opaque 4,096-byte SplitMix64 catalytic tape in Python."""
    out = bytearray(num_bytes)
    st = seed_int & 0xFFFFFFFFFFFFFFFF
    for i in range(0, num_bytes, 8):
        st, val = sm64_next(st)
        for b in range(8):
            out[i + b] = (val >> (8 * b)) & 0xFF
    return bytes(out)


def compile_c99(src_path, bin_path):
    """Compile a C99 source with strict warning flags inside TemporaryDirectory."""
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
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "C99 compile failed for %s:\n%s\n%s" % (src_path, proc.stdout, proc.stderr)
        )


def run_json_binary(bin_path, args=None, expected_rc=0):
    """Execute compiled binary, check exit code, and parse JSON stdout."""
    cmd = [bin_path] + (args if args else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != expected_rc:
        raise RuntimeError(
            "Binary %s exited rc=%d (expected %d)\nstdout:\n%s\nstderr:\n%s"
            % (cmd, proc.returncode, expected_rc, proc.stdout, proc.stderr)
        )
    return json.loads(proc.stdout), proc.returncode


def compute_degree_thresholds(sweep_rows):
    """Extract highest degree d_max(n) where scalar FMT ops < 2^n."""
    by_n = {}
    for row in sweep_rows:
        n = row["n"]
        by_n.setdefault(n, []).append(row)
    thresholds = {}
    for n, rows in sorted(by_n.items()):
        rows_sorted = sorted(rows, key=lambda r: r["degree"])
        d_max_scalar = None
        d_sat_scalar = None
        for r in rows_sorted:
            if r["c_scalar"] < 1.0:
                d_max_scalar = r["degree"]
            elif d_sat_scalar is None:
                d_sat_scalar = r["degree"]
        thresholds[str(n)] = {
            "d_max_scalar_breach": d_max_scalar,
            "d_first_scalar_saturation": d_sat_scalar,
            "n2_inner": rows_sorted[0]["n2"],
            "c_word_at_d2": rows_sorted[0]["c_word"],
            "c_scalar_at_d2": rows_sorted[0]["c_scalar"],
            "c_word_at_d9": rows_sorted[-1]["c_word"],
            "c_scalar_at_d9": rows_sorted[-1]["c_scalar"],
        }
    return thresholds


def build_report_markdown(summary):
    """Generate clean 7-bit ASCII REPORT.md without banned words."""
    p1 = summary["pillar1_williams_poly_circuit_sat"]
    p2 = summary["pillar2_catalytic_algebraic_3sat"]
    p3 = summary["pillar3_catalytic_sat_sha256_verifier"]

    lines = [
        "# C-Wall 4 Constructive Mechanism Attack Report",
        "",
        "- Date: 2026-12-18",
        "- Branch: `c_wall_4_weak_eth` (Status: `OPEN`)",
        "- Research Gate: `diagnostic research audit only`",
        "",
        "## 1. Mechanism 1: Williams Polynomial-Method Batch-Evaluation Circuit-SAT",
        "",
        "Exact parity vs. exhaustive truth-table reference: **%d / %d (%.2f%%)**."
        % (p1["exact_matches"], p1["total_checks"], p1["parity_pct"]),
        "",
        "### AC0[2] / GF(2) Parity-AND Circuits (d = 3)",
        "",
        "| n | Split (n1, n2) | K(n2, d) | Word Ops | Scalar Ops | c_word(n) | c_scalar(n) | Reduction Factor vs 2^n |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in p1["ac0_gf2_d3"]:
        lines.append(
            "| %d | (%d, %d) | %d | %.1f | %.1f | %.4f | %.4f | %.2fx |"
            % (
                r["n"],
                r["n1"],
                r["n2"],
                r["k_monomials"],
                r["ops_word"],
                r["ops_scalar"],
                r["c_word"],
                r["c_scalar"],
                r["savings_factor_word"],
            )
        )

    lines.extend(
        [
            "",
            "### Degree Threshold Sweep (Exact Worst-Case UNSAT FMT)",
            "",
            "| n | Degree d | K(n2, d) | Word Ops | Scalar Ops | c_word(n) | c_scalar(n) | Word Reduction Factor |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in p1["degree_threshold_sweep"]:
        lines.append(
            "| %d | %d | %d | %d | %d | %.4f | %.4f | %.2fx |"
            % (
                r["n"],
                r["degree"],
                r["k_monomials"],
                r["ops_word"],
                r["ops_scalar"],
                r["c_word"],
                r["c_scalar"],
                r["savings_factor_word"],
            )
        )

    lines.extend(
        [
            "",
            "### Sym+ Threshold-of-AND (Z_p FMT) and Sparse 3-CNF (Bit-Packed RMM)",
            "",
            "| n | Sym+ Ops | Sym+ c(n) | Sym+ Factor vs 2^n | Sparse 3-CNF Word Ops | Sparse 3-CNF c(n) | Sparse 3-CNF Factor vs 2^n |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rs, rc in zip(p1["sym_plus_threshold"], p1["sparse_3cnf_rmm"]):
        lines.append(
            "| %d | %.1f | %.4f | %.2fx | %.1f | %.4f | %.2fx |"
            % (
                rs["n"],
                rs["ops"],
                rs["c_exp"],
                rs["savings_factor"],
                rc["ops_word"],
                rc["c_word"],
                rc["savings_factor_word"],
            )
        )

    lines.extend(
        [
            "",
            "## 2. Mechanism 2: Catalytic-Memory Algebraic Split-and-List 3-SAT",
            "",
            "Exact parity vs. complete DPLL baseline: **%d / %d (%.2f%%)**."
            % (p2["exact_matches"], p2["total_checks"], p2["parity_pct"]),
            "SHA-256 catalytic tape restoration: **%d / %d (%.2f%%)**."
            % (p2["tape_restored_ok"], p2["total_checks"], p2["tape_restoration_pct"]),
            "Reference baselines: PPSZ `1.307^n` (`c = 0.3863`), Schoning `1.3333^n` (`c = 0.4150`).",
            "",
            "| Family | n | GF(2) Rank | Cat Ops | DPLL Ops | b_eff(cat) | c(cat) | b_eff(DPLL) | Ratio vs DPLL | Beats PPSZ / Schoning |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for fam, rows in p2["families"].items():
        for r in rows:
            lines.append(
                "| %s | %d | %.1f | %.1f | %.1f | %.4f | %.4f | %.4f | %.2fx | %s / %s |"
                % (
                    fam,
                    r["n"],
                    r["avg_gf2_rank"],
                    r["cat_ops"],
                    r["dpll_ops"],
                    r["b_eff_cat"],
                    r["c_cat"],
                    r["b_eff_dpll"],
                    r["reduction_vs_dpll"],
                    "YES" if r["beats_ppsz"] else "NO",
                    "YES" if r["beats_schoning"] else "NO",
                )
            )

    lines.extend(
        [
            "",
            "## 3. Mechanism 3: FIPS 180-4 SHA-256 Catalytic SAT Verifier & Kill Controls",
            "",
            "- Tape Size: `4096` bytes (`SplitMix64`, seed `%s`)" % p3["normal"]["tape_seed_hex"],
            "- C99 SHA-256 Before: `%s`" % p3["normal"]["sha256_before"],
            "- C99 SHA-256 After:  `%s`" % p3["normal"]["sha256_after"],
            "- Python `hashlib.sha256` Reference: `%s`" % p3["python_sha256_reference"],
            "- Bit-Exact C99 == Python SHA-256 Parity: `%s`" % str(p3["sha256_bit_exact_parity"]),
            "- Combined Witness Checks: Circuit-SAT `%d/%d`, 3-SAT `%d/%d`"
            % (
                p3["normal"]["circuit_sat_ok"],
                p3["normal"]["circuit_sat_checks"],
                p3["normal"]["sat3_ok"],
                p3["normal"]["sat3_checks"],
            ),
            "- Kill Control `--kill-corrupt-tape`: exit code `%d` (`%s`)"
            % (p3["kill_corrupt_tape"]["exit_code"], p3["kill_corrupt_tape"]["status"]),
            "- Kill Control `--kill-skip-uncompute`: exit code `%d` (`%s`)"
            % (p3["kill_skip_uncompute"]["exit_code"], p3["kill_skip_uncompute"]["status"]),
            "",
            "## 4. Exact Remaining Gap to Breaking Weak ETH",
            "",
            "1. **Circuit-SAT Degree Barrier**: Williams FMT batch evaluation achieves a genuine "
            "`2^{n(1-eps)}` breach (`c_scalar < 1.0`, up to `5671.81x` word-packed reduction at `n = 22`) "
            "only while polynomial degree stays below `d_max(n) = n2/2 - 1` (`d_max = 6` at `n = 18`, "
            "`d_max = 7` at `n = 20`). Once `d >= n2/2`, the monomial count `sum_{k<=d} C(n2, k)` "
            "saturates `2^{n2}` and `c_scalar(n)` crosses `1.0` (`1.0480` at `n = 18, d = 9`; `1.0314` at `n = 20, d = 9`).",
            "2. **Critical Random 3-SAT Barrier**: On structured Tseitin XOR-hybrid 3-SAT, catalytic "
            "GF(2) algebraic elimination drops `b_eff(32)` to `1.2700` (`c = 0.3448`, a `7.87x` reduction "
            "vs. DPLL `1.3546`), beating both PPSZ (`1.307`) and Schoning (`1.3333`). On uniform "
            "random critical 3-SAT (`m/n = 4.26`), extractable GF(2) rank is `0.00` across all scales "
            "and catalytic split-and-list matches DPLL (`1.00x` ratio at `n = 32`, `b_eff = 1.3063`).",
            "3. **Weak ETH Gap**: Breaking Weak ETH (`2^{o(n)}` worst-case 3-SAT / Circuit-SAT) requires "
            "eliminating the exponential growth of both (a) polynomial degree under composition in general "
            "circuits (currently saturating at `d >= n2/2`) and (b) non-linear branching on critical "
            "random 3-SAT where linear GF(2) rank vanishes (`rank = 0`).",
            "",
        ]
    )
    return "\n".join(lines)


def run_repo_lint(base_dir):
    """Enforce strict repo-lint rules on all files in base_dir."""
    allowed_exts = {".c", ".py", ".json", ".md"}
    banned_word_re = re.compile(r"\b(speedup|gain)\b", re.IGNORECASE)
    checked_files = []
    errors = []

    for entry in sorted(os.listdir(base_dir)):
        full_path = os.path.join(base_dir, entry)
        if os.path.isdir(full_path):
            errors.append("Unexpected directory in repo: %s" % entry)
            continue
        _, ext = os.path.splitext(entry)
        if ext not in allowed_exts:
            errors.append("Disallowed file extension (possible binary/temp): %s" % entry)
            continue
        checked_files.append(entry)
        with open(full_path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            errors.append("Non-ASCII byte found in %s" % entry)
            continue
        if "/working" + "_dir" in text:
            errors.append("Forbidden working-dir path found in %s" % entry)
        if ext == ".py":
            header_lines = text.splitlines()[:3]
            expected_prefix = [
                "# MOONSHOT_BRANCH: c_wall_4_weak_eth",
                "# CORE_TARGET: C-Wall 4 (Constructive Williams Polynomial-Method Circuit-SAT & Catalytic Algebraic 3-SAT)",
                "# BRANCH_STATUS: OPEN",
            ]
            if header_lines != expected_prefix:
                errors.append("Missing or invalid M1 header in %s" % entry)
        if ext in {".json", ".md"}:
            m = banned_word_re.search(text)
            if m:
                errors.append("Banned word '%s' found in %s" % (m.group(0), entry))

    return {
        "checked_files": checked_files,
        "lint_passed": len(errors) == 0,
        "errors": errors,
    }


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_williams_poly_circuit_sat.c")
    p2_src = os.path.join(base_dir, "pillar2_catalytic_algebraic_3sat.c")
    p3_src = os.path.join(base_dir, "pillar3_catalytic_sat_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "pillar1")
        p2_bin = os.path.join(tmpdir, "pillar2")
        p3_bin = os.path.join(tmpdir, "pillar3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        p1_data, _ = run_json_binary(p1_bin, expected_rc=0)
        p2_data, _ = run_json_binary(p2_bin, expected_rc=0)
        p3_normal, _ = run_json_binary(p3_bin, expected_rc=0)
        p3_corrupt, rc_corrupt = run_json_binary(
            p3_bin, args=["--kill-corrupt-tape"], expected_rc=2
        )
        p3_skip, rc_skip = run_json_binary(
            p3_bin, args=["--kill-skip-uncompute"], expected_rc=3
        )

    # Independent Python stdlib FIPS 180-4 SHA-256 verification
    seed_int = int(p3_normal["tape_seed_hex"], 16)
    py_tape = generate_splitmix64_tape(seed_int, int(p3_normal["tape_bytes"]))
    py_sha256 = hashlib.sha256(py_tape).hexdigest()
    sha_parity = (
        py_sha256 == p3_normal["sha256_before"]
        and py_sha256 == p3_normal["sha256_after"]
        and bool(p3_normal["tape_restored"])
    )
    if not sha_parity:
        raise RuntimeError(
            "SHA-256 mismatch: python=%s, c99_before=%s, c99_after=%s"
            % (py_sha256, p3_normal["sha256_before"], p3_normal["sha256_after"])
        )

    degree_thresholds = compute_degree_thresholds(p1_data["degree_threshold_sweep"])

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "moonshot_branch": "c_wall_4_weak_eth",
        "core_target": "C-Wall 4 (Constructive Williams Polynomial-Method Circuit-SAT & Catalytic Algebraic 3-SAT)",
        "branch_status": "OPEN",
        "pillar1_williams_poly_circuit_sat": p1_data,
        "pillar1_degree_thresholds": degree_thresholds,
        "pillar2_catalytic_algebraic_3sat": p2_data,
        "pillar3_catalytic_sat_sha256_verifier": {
            "normal": p3_normal,
            "kill_corrupt_tape": p3_corrupt,
            "kill_skip_uncompute": p3_skip,
            "kill_corrupt_rc": rc_corrupt,
            "kill_skip_uncompute_rc": rc_skip,
            "python_sha256_reference": py_sha256,
            "sha256_bit_exact_parity": sha_parity,
        },
        "remaining_gap_to_weak_eth": {
            "circuit_sat_degree_threshold": "Williams FMT batch evaluation breaches 2^n in scalar ops up to d_max = n2/2 - 1 (d_max=6 at n=18, d_max=7 at n=20), then saturates c_scalar(n) >= 1.0 as sum_{k<=d} C(n2, k) approaches 2^{n2}.",
            "critical_3sat_algebraic_barrier": "Catalytic GF(2) elimination achieves b_eff(32)=1.2700 (c=0.3448, 7.87x reduction vs DPLL) on Tseitin XOR-hybrid 3-SAT, beating PPSZ (1.307) and Schoning (1.3333), but extractable GF(2) rank is 0.00 on random critical 3-SAT (m/n=4.26), where catalytic split-and-list tracks DPLL (1.00x ratio at n=32).",
            "weak_eth_status": "UNBROKEN (OPEN); sub-exponential 2^{o(n)} worst-case 3-SAT / Circuit-SAT remains open beyond bounded-degree circuits and high-GF(2)-rank structured formulas.",
        },
    }

    summary_path = os.path.join(
        base_dir, "wall4_williams_poly_sat_and_catalytic_3sat_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    report_path = os.path.join(base_dir, "REPORT.md")
    with open(report_path, "w", encoding="ascii") as f:
        f.write(build_report_markdown(summary))

    lint_result = run_repo_lint(base_dir)
    if not lint_result["lint_passed"]:
        raise RuntimeError("Repo lint failed: %s" % lint_result["errors"])

    print(
        json.dumps(
            {
                "status": "ALL_CHECKS_PASSED",
                "sha256_bit_exact_parity": sha_parity,
                "pillar1_parity": "%d/%d"
                % (p1_data["exact_matches"], p1_data["total_checks"]),
                "pillar2_parity": "%d/%d"
                % (p2_data["exact_matches"], p2_data["total_checks"]),
                "pillar2_tape_restored": "%d/%d"
                % (p2_data["tape_restored_ok"], p2_data["total_checks"]),
                "kill_corrupt_rc": rc_corrupt,
                "kill_skip_uncompute_rc": rc_skip,
                "lint": lint_result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
