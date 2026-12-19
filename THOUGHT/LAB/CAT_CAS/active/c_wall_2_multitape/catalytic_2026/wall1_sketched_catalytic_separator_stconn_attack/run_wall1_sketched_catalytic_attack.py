# MOONSHOT_BRANCH: c_wall_1_stconn
# CORE_TARGET: C-Wall 1 (Constructive Bilinear-Sketched & Catalytic High-Separator GF(p) Schur STCONN)
# BRANCH_STATUS: OPEN

import csv
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile

GF_P = 1000000007
TAPE_BYTES = 4096
TAPE_WORDS = TAPE_BYTES // 8
TAPE_SEED = 0xCAFEBABE12345678


def splitmix64_next(state):
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def expected_tape_sha256():
    state = TAPE_SEED
    q_limit = ((1 << 64) - 1) // GF_P * GF_P
    words = []
    for _ in range(TAPE_WORDS):
        state, w = splitmix64_next(state)
        if w >= q_limit:
            w -= GF_P
        words.append(w)
    raw = struct.pack("<" + "Q" * TAPE_WORDS, *words)
    return hashlib.sha256(raw).hexdigest()


def fit_alpha(points):
    """Fit S_clean(n) = c * (log2 n)^alpha via OLS in log-log space."""
    xs = [math.log(math.log2(n)) for n, _ in points]
    ys = [math.log(s) for _, s in points]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return (num / den) if den > 0 else 0.0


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
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compilation failed for {src_path}:\n{res.stderr}")


def parse_kv_line(line):
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def lint_directory(base_dir):
    allowed_ext = {".c", ".py", ".json", ".md"}
    forbidden_substrings = ["/work" + "ing_dir", "speedup", "gain"]
    errors = []
    for name in sorted(os.listdir(base_dir)):
        path = os.path.join(base_dir, name)
        if not os.path.isfile(path):
            errors.append(f"Non-file entry: {name}")
            continue
        _, ext = os.path.splitext(name)
        if ext not in allowed_ext:
            errors.append(f"Disallowed file extension: {name}")
            continue
        with open(path, "rb") as f:
            raw = f.read()
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            errors.append(f"Non-ASCII bytes in {name}")
            continue
        lower = text.lower()
        for bad in forbidden_substrings:
            if bad in lower:
                # Skip self-check literal list in this script
                if name == os.path.basename(__file__) and bad in ("/work" + "ing_dir", "speedup", "gain"):
                    continue
                errors.append(f"Forbidden token '{bad}' in {name}")
    return errors


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(base_dir, "pillar1_bilinear_sketched_separator_stconn.c")
    p2_src = os.path.join(base_dir, "pillar2_catalytic_separator_buffer_stconn.c")
    p3_src = os.path.join(base_dir, "pillar3_sketched_catalytic_sha256_verifier.c")

    with tempfile.TemporaryDirectory() as tmpdir:
        p1_bin = os.path.join(tmpdir, "p1")
        p2_bin = os.path.join(tmpdir, "p2")
        p3_bin = os.path.join(tmpdir, "p3")

        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        r1 = subprocess.run([p1_bin], capture_output=True, text=True, check=True)
        r2 = subprocess.run([p2_bin], capture_output=True, text=True, check=True)
        r3 = subprocess.run([p3_bin], capture_output=True, text=True, check=True)
        r3_corrupt = subprocess.run([p3_bin, "--kill-corrupt-tape"], capture_output=True, text=True, check=False)
        r3_skip = subprocess.run([p3_bin, "--kill-skip-uncompute"], capture_output=True, text=True, check=False)

    # Parse Mechanism 1
    m1_rows = list(csv.DictReader(io.StringIO(r1.stdout)))
    m1_by_family = {}
    for row in m1_rows:
        fam = row["family"]
        c_key = f"c={row['c_mult']}"
        m1_by_family.setdefault(fam, {}).setdefault(c_key, []).append(row)

    m1_summary = {}
    for fam, c_map in m1_by_family.items():
        m1_summary[fam] = {}
        for c_key, rows in c_map.items():
            total = len(rows)
            fps = sum(int(r["fp"]) for r in rows)
            fns = sum(int(r["fn"]) for r in rows)
            pts = sorted({(int(r["n"]), float(r["clean_bits"])) for r in rows})
            alpha = round(fit_alpha(pts), 4)
            ratios = [float(r["ratio_s_log2_sq"]) for r in rows]
            avg_us = sum(float(r["time_us"]) for r in rows) / total
            max_sep = max(int(r["sep_size"]) for r in rows)
            max_rk = max(int(r["sep_rank"]) for r in rows)
            rank_deficient_cases = sum(1 for r in rows if int(r["sep_rank"]) > int(r["k"]))
            m1_summary[fam][c_key] = {
                "instances": total,
                "false_positives": fps,
                "false_negatives": fns,
                "error_rate": round((fps + fns) / total, 4),
                "fitted_alpha": alpha,
                "min_s_clean_over_log2_sq": round(min(ratios), 4),
                "max_s_clean_over_log2_sq": round(max(ratios), 4),
                "mean_time_us": round(avg_us, 2),
                "max_separator_size": max_sep,
                "max_separator_rank": max_rk,
                "rank_deficient_instances": rank_deficient_cases,
            }

    # Parse Mechanism 2
    m2_rows = list(csv.DictReader(io.StringIO(r2.stdout)))
    m2_by_family = {}
    for row in m2_rows:
        m2_by_family.setdefault(row["family"], []).append(row)

    m2_summary = {}
    for fam, rows in m2_by_family.items():
        total = len(rows)
        exact = sum(int(r["exact_match"]) for r in rows)
        restored = sum(int(r["tape_restored"]) for r in rows)
        pts = sorted({(int(r["n"]), float(r["clean_bits"])) for r in rows})
        alpha = round(fit_alpha(pts), 4)
        ratios = [float(r["ratio_s_log2_sq"]) for r in rows]
        cat_bytes_max = max(int(r["cat_bytes"]) for r in rows)
        avg_us = sum(float(r["time_us"]) for r in rows) / total
        m2_summary[fam] = {
            "instances": total,
            "exact_matches": exact,
            "tape_restored_matches": restored,
            "fitted_alpha": alpha,
            "min_s_clean_over_log2_sq": round(min(ratios), 4),
            "max_s_clean_over_log2_sq": round(max(ratios), 4),
            "max_catalytic_tape_bytes": cat_bytes_max,
            "mean_time_us": round(avg_us, 2),
        }

    # Parse Mechanism 3
    m3_kv = parse_kv_line(r3.stdout)
    py_sha = expected_tape_sha256()
    c_sha_before = m3_kv.get("sha256_before", "")
    c_sha_after = m3_kv.get("sha256_after", "")
    sha_match_py = (py_sha == c_sha_before == c_sha_after)

    if not sha_match_py:
        raise RuntimeError(f"SHA-256 mismatch: py={py_sha}, c_before={c_sha_before}, c_after={c_sha_after}")
    if r3_corrupt.returncode != 2:
        raise RuntimeError(f"Kill control --kill-corrupt-tape returned {r3_corrupt.returncode}, expected 2")
    if r3_skip.returncode != 3:
        raise RuntimeError(f"Kill control --kill-skip-uncompute returned {r3_skip.returncode}, expected 3")

    summary = {
        "research_gate": "diagnostic research audit only",
        "date": "2026-12-18",
        "branch": "c_wall_1_stconn",
        "target": "C-Wall 1 (Constructive Bilinear-Sketched & Catalytic High-Separator GF(p) Schur STCONN)",
        "field_prime_p": GF_P,
        "catalytic_tape_bytes": TAPE_BYTES,
        "mechanism_1_bilinear_sketched_separator": m1_summary,
        "mechanism_2_catalytic_separator_buffer": m2_summary,
        "mechanism_3_sha256_verifier": {
            "status": m3_kv.get("VERIFIER_STATUS", "FAIL"),
            "total_instances": int(m3_kv.get("total", "0")),
            "exact_matches": int(m3_kv.get("exact_matches", "0")),
            "sha256_restored_matches": int(m3_kv.get("sha_matches", "0")),
            "python_hashlib_sha256": py_sha,
            "c99_fips180_4_sha256_before": c_sha_before,
            "c99_fips180_4_sha256_after": c_sha_after,
            "c99_equals_python_sha256": sha_match_py,
            "kill_corrupt_tape_rc": r3_corrupt.returncode,
            "kill_skip_uncompute_rc": r3_skip.returncode,
        },
    }

    out_json = os.path.join(base_dir, "wall1_sketched_catalytic_separator_stconn_attack_summary.json")
    with open(out_json, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    lint_errors = lint_directory(base_dir)
    if lint_errors:
        raise RuntimeError("Repo-lint errors:\n" + "\n".join(lint_errors))

    print("ALL_CHECKS_PASSED")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
