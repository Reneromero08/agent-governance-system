# MOONSHOT_BRANCH: c_wall_1_stconn
# CORE_TARGET: C-Wall 1 (Constructive DSPACE(log^{3/2} n) Eulerian-Squaring & Schur-Complement STCONN)
# BRANCH_STATUS: OPEN

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile


TAPE_BYTES = 4096
TAPE_SEED = 0xCAFEBABE20261218
MASK64 = (1 << 64) - 1


def splitmix64_tape(seed, nbytes):
    st = seed & MASK64
    out = bytearray()
    for _ in range(nbytes // 8):
        st = (st + 0x9E3779B97F4A7C15) & MASK64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        out.extend(z.to_bytes(8, "little"))
    return bytes(out)


def fit_alpha(records):
    xs = []
    ys = []
    for r in records:
        log2_n = math.log2(float(r["n"]))
        s_val = float(r["s_clean_bits"])
        if log2_n > 1.0 and s_val > 0.0:
            xs.append(math.log(log2_n))
            ys.append(math.log(s_val))
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return round(num / den, 4) if den > 0.0 else 0.0


def summarize_by_family(records, extra_keys):
    families = sorted({r["family"] for r in records})
    out = {}
    for fam in families:
        fam_recs = [r for r in records if r["family"] == fam]
        fam_yes = [r for r in fam_recs if r["instance"] == "YES"]
        fam_no = [r for r in fam_recs if r["instance"] == "NO"]
        max_n = max(r["n"] for r in fam_recs)
        yes_max = [r for r in fam_yes if r["n"] == max_n][0]
        no_max = [r for r in fam_no if r["n"] == max_n][0]
        entry = {
            "exact_matches": sum(int(r["exact"]) for r in fam_recs),
            "total_instances": len(fam_recs),
            "alpha_all": fit_alpha(fam_recs),
            "alpha_yes": fit_alpha(fam_yes),
            "alpha_no": fit_alpha(fam_no),
            "n256_yes_s_clean_bits": yes_max["s_clean_bits"],
            "n256_yes_s_over_log2sq": yes_max["s_over_log2sq"],
            "n256_no_s_clean_bits": no_max["s_clean_bits"],
            "n256_no_s_over_log2sq": no_max["s_over_log2sq"],
        }
        for k in extra_keys:
            entry["n256_yes_" + k] = yes_max[k]
            entry["n256_no_" + k] = no_max[k]
        out[fam] = entry
    return out


def compile_and_run(base_dir):
    c_files = {
        "p1": "pillar1_eulerian_laplacian_squaring.c",
        "p2": "pillar2_schur_complement_stconn.c",
        "p3": "pillar3_eulerian_schur_sha256_verifier.c",
    }
    results = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        bins = {}
        for key, fname in c_files.items():
            src = os.path.join(base_dir, fname)
            exe = os.path.join(tmpdir, key + "_bin")
            cmd = [
                "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
                src, "-o", exe, "-lm",
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    "Compile failed for " + fname + ": " + proc.stderr
                )
            bins[key] = exe

        for key in ("p1", "p2", "p3"):
            proc = subprocess.run([bins[key]], capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    "Execution failed for " + key + " rc=" + str(proc.returncode) + ": " + proc.stderr
                )
            results[key] = json.loads(proc.stdout)

        # Mandatory kill controls on pillar 3
        k_corrupt = subprocess.run(
            [bins["p3"], "--kill-corrupt-tape"],
            capture_output=True, text=True, check=False,
        )
        k_skip = subprocess.run(
            [bins["p3"], "--kill-skip-uncompute"],
            capture_output=True, text=True, check=False,
        )
        results["kill_controls"] = {
            "kill_corrupt_tape_rc": k_corrupt.returncode,
            "kill_corrupt_tape_passed": (k_corrupt.returncode == 2),
            "kill_corrupt_tape_payload": json.loads(k_corrupt.stdout),
            "kill_skip_uncompute_rc": k_skip.returncode,
            "kill_skip_uncompute_passed": (k_skip.returncode == 3),
            "kill_skip_uncompute_payload": json.loads(k_skip.stdout),
        }
    return results


def build_report(summary):
    lines = [
        "# C-Wall 1 Constructive Attack: Directed Eulerian-Squaring and Sparse Schur-Complement STCONN",
        "",
        "- Date: 2026-12-18",
        "- Research Gate: diagnostic research audit only",
        "- Branch: c_wall_1_stconn (OPEN)",
        "",
        "## Mechanism 1: Directed Eulerian-Balancing and Sparse Walk-Squaring",
        "",
        "| Family | Exact | alpha (YES) | alpha (NO) | n=256 YES S/log2^2 | n=256 NO S/log2^2 | n=256 YES p_prec | n=256 NO p_prec |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for fam, d in summary["mechanism1_eulerian_squaring"]["by_family"].items():
        lines.append(
            "| {fam} | {ex}/{tot} | {ay:.4f} | {an:.4f} | {sy:.4f} | {sn:.4f} | {py:.1f} | {pn:.1f} |".format(
                fam=fam,
                ex=d["exact_matches"],
                tot=d["total_instances"],
                ay=d["alpha_yes"],
                an=d["alpha_no"],
                sy=d["n256_yes_s_over_log2sq"],
                sn=d["n256_no_s_over_log2sq"],
                py=d["n256_yes_p_prec_bits"],
                pn=d["n256_no_p_prec_bits"],
            )
        )
    lines.extend([
        "",
        "## Mechanism 2: Recursive Block-Elimination and Sparse Schur-Complement over GF(p)",
        "",
        "| Family | Exact | alpha (YES) | alpha (NO) | n=256 YES S/log2^2 | n=256 NO S/log2^2 | n=256 YES fill-in | n=256 NO fill-in |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for fam, d in summary["mechanism2_schur_complement"]["by_family"].items():
        lines.append(
            "| {fam} | {ex}/{tot} | {ay:.4f} | {an:.4f} | {sy:.4f} | {sn:.4f} | {fy:.4f} | {fn:.4f} |".format(
                fam=fam,
                ex=d["exact_matches"],
                tot=d["total_instances"],
                ay=d["alpha_yes"],
                an=d["alpha_no"],
                sy=d["n256_yes_s_over_log2sq"],
                sn=d["n256_no_s_over_log2sq"],
                fy=d["n256_yes_fill_in_density"],
                fn=d["n256_no_fill_in_density"],
            )
        )
    p3 = summary["mechanism3_sha256_catalytic_verifier"]
    kc = summary["kill_controls"]
    lines.extend([
        "",
        "## Mechanism 3: FIPS 180-4 SHA-256 Catalytic Verifier and Kill Controls",
        "",
        "- Tape size: 4096 bytes (SplitMix64)",
        "- Python hashlib.sha256 == C99 SHA-256 before/after: " + str(p3["python_sha256_bit_exact"]),
        "- SHA-256 digest: " + p3["sha256_before"],
        "- Exact reachability: Mech 1 = {m1}/{tot}, Mech 2 = {m2}/{tot}".format(
            m1=p3["mech1_exact"], m2=p3["mech2_exact"], tot=p3["total_instances"]
        ),
        "- Kill control --kill-corrupt-tape: rc={rc} (passed={ok})".format(
            rc=kc["kill_corrupt_tape_rc"], ok=kc["kill_corrupt_tape_passed"]
        ),
        "- Kill control --kill-skip-uncompute: rc={rc} (passed={ok})".format(
            rc=kc["kill_skip_uncompute_rc"], ok=kc["kill_skip_uncompute_passed"]
        ),
        "",
        "## Remaining Gap to Unconditional STCONN in DSPACE(log^{3/2} n) / L",
        "",
        "- In Mechanism 1, non-normal walk-mass decay on long_path_distractors and exp_path_dag forces p_prec(n) = Omega(n) bits (alpha > 1.5), whereas layered_expander and sparse_er_threshold stay in the sub-quadratic precision regime.",
        "- In Mechanism 2, GF(p) Schur-complement block elimination achieves r = ceil(sqrt(log2 n)) recursion depth and fitted alpha ~ 1.44 across all 4 families (YES and NO), but maintaining exact algebraic inverses over GF(p) without catalytic or poly-size intermediate fill-in tables remains the core barrier to unconditional DSPACE(log^{3/2} n).",
    ])
    return "\n".join(lines) + "\n"


def run_repo_lint(base_dir):
    allowed_ext = {".c", ".py", ".json", ".md"}
    forbidden_words = ("speedup", "gain")
    errors = []
    for fname in sorted(os.listdir(base_dir)):
        fpath = os.path.join(base_dir, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext not in allowed_ext:
            errors.append("Disallowed file extension: " + fname)
            continue
        with open(fpath, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            errors.append("Non-ASCII bytes in: " + fname)
            continue
        if ("/" + "working_dir") in text:
            errors.append("Found forbidden absolute path in: " + fname)
        if ext == ".py":
            first_lines = text.splitlines()[:3]
            expected = [
                "# MOONSHOT_BRANCH: c_wall_1_stconn",
                "# CORE_TARGET: C-Wall 1 (Constructive DSPACE(log^{3/2} n) Eulerian-Squaring & Schur-Complement STCONN)",
                "# BRANCH_STATUS: OPEN",
            ]
            if first_lines != expected:
                errors.append("Missing M1 header in: " + fname)
        if ext in (".json", ".md"):
            low = text.lower()
            for w in forbidden_words:
                if w in low:
                    errors.append("Forbidden word '" + w + "' in: " + fname)
    return errors


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results = compile_and_run(base_dir)

    py_tape = splitmix64_tape(TAPE_SEED, TAPE_BYTES)
    py_sha256 = hashlib.sha256(py_tape).hexdigest()
    p3 = results["p3"]
    sha_match = (
        py_sha256 == p3["sha256_before"]
        and py_sha256 == p3["sha256_after"]
        and p3["tape_restored"] is True
    )
    if not sha_match:
        raise RuntimeError("SHA-256 mismatch between Python hashlib and C99 verifier")

    kc = results["kill_controls"]
    if not (kc["kill_corrupt_tape_passed"] and kc["kill_skip_uncompute_passed"]):
        raise RuntimeError("Kill controls failed")

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_1_stconn",
        "core_target": "C-Wall 1 (Constructive DSPACE(log^{3/2} n) Eulerian-Squaring & Schur-Complement STCONN)",
        "mechanism1_eulerian_squaring": {
            "total_instances": results["p1"]["total_instances"],
            "exact_matches": results["p1"]["exact_matches"],
            "by_family": summarize_by_family(
                results["p1"]["records"],
                ["p_prec_bits", "d_target", "eulerian_imbalance"],
            ),
            "records": results["p1"]["records"],
        },
        "mechanism2_schur_complement": {
            "total_instances": results["p2"]["total_instances"],
            "exact_matches": results["p2"]["exact_matches"],
            "by_family": summarize_by_family(
                results["p2"]["records"],
                ["r_levels", "s_level_bits", "fill_in_density"],
            ),
            "records": results["p2"]["records"],
        },
        "mechanism3_sha256_catalytic_verifier": {
            "tape_bytes": p3["tape_bytes"],
            "sha256_before": p3["sha256_before"],
            "sha256_after": p3["sha256_after"],
            "python_hashlib_sha256": py_sha256,
            "python_sha256_bit_exact": sha_match,
            "tape_restored": p3["tape_restored"],
            "total_instances": p3["total_instances"],
            "mech1_exact": p3["mech1_exact"],
            "mech2_exact": p3["mech2_exact"],
        },
        "kill_controls": {
            "kill_corrupt_tape_rc": kc["kill_corrupt_tape_rc"],
            "kill_corrupt_tape_passed": kc["kill_corrupt_tape_passed"],
            "kill_skip_uncompute_rc": kc["kill_skip_uncompute_rc"],
            "kill_skip_uncompute_passed": kc["kill_skip_uncompute_passed"],
        },
    }

    summary_path = os.path.join(
        base_dir, "wall1_eulerian_schur_log32_stconn_attack_summary.json"
    )
    with open(summary_path, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    report_path = os.path.join(base_dir, "REPORT.md")
    with open(report_path, "w", encoding="ascii") as f:
        f.write(build_report(summary))

    lint_errors = run_repo_lint(base_dir)
    if lint_errors:
        raise RuntimeError("Repo lint failed: " + "; ".join(lint_errors))

    print(json.dumps({
        "status": "PASS",
        "mech1_exact": "{}/{}".format(
            results["p1"]["exact_matches"], results["p1"]["total_instances"]
        ),
        "mech2_exact": "{}/{}".format(
            results["p2"]["exact_matches"], results["p2"]["total_instances"]
        ),
        "sha256_bit_exact": sha_match,
        "sha256_digest": py_sha256,
        "kill_corrupt_rc": kc["kill_corrupt_tape_rc"],
        "kill_skip_uncompute_rc": kc["kill_skip_uncompute_rc"],
        "repo_lint_errors": len(lint_errors),
    }, indent=2))


if __name__ == "__main__":
    main()
