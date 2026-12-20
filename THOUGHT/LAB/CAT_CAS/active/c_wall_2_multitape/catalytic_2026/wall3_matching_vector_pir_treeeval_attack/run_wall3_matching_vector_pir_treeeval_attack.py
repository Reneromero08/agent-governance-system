# MOONSHOT_BRANCH: c_wall_2_multitape
# CORE_TARGET: C-Wall 3 (Composite-Modulus Z_6 Matching-Vector PIR Catalytic TreeEval on General Random-Oracle Gate Tables)
# BRANCH_STATUS: OPEN

import hashlib
import json
import os
import subprocess
import sys


def splitmix64_tape(seed: int, nbytes: int = 4096) -> bytes:
    mask64 = (1 << 64) - 1
    st = seed & mask64
    out = bytearray(nbytes)
    for i in range(0, nbytes, 8):
        st = (st + 0x9E3779B97F4A7C15) & mask64
        z = st
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = (z ^ (z >> 31)) & mask64
        for j in range(8):
            out[i + j] = (z >> (8 * j)) & 0xFF
    return bytes(out)


def compile_c99(src: str, out_bin: str) -> None:
    cmd = ["gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", src, "-o", out_bin, "-lm"]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Compile failed for {src}:\n{res.stderr}")


def run_bin(bin_path: str, args=None):
    cmd = [bin_path] + (args if args else [])
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    p1_src = os.path.join(here, "pillar1_z6_mv_pir_catalytic_treeeval.c")
    p2_src = os.path.join(here, "pillar2_mv_dimension_catalytic_barrier.c")
    p3_src = os.path.join(here, "pillar3_mv_pir_sha256_verifier.c")

    p1_bin = os.path.join(here, "_pillar1_bin")
    p2_bin = os.path.join(here, "_pillar2_bin")
    p3_bin = os.path.join(here, "_pillar3_bin")

    binaries = [p1_bin, p2_bin, p3_bin]
    try:
        compile_c99(p1_src, p1_bin)
        compile_c99(p2_src, p2_bin)
        compile_c99(p3_src, p3_bin)

        r1 = run_bin(p1_bin)
        if r1.returncode != 0:
            raise RuntimeError(f"Pillar 1 failed (rc={r1.returncode}): {r1.stderr}\n{r1.stdout}")
        pillar1 = json.loads(r1.stdout)

        r2 = run_bin(p2_bin)
        if r2.returncode != 0:
            raise RuntimeError(f"Pillar 2 failed (rc={r2.returncode}): {r2.stderr}\n{r2.stdout}")
        pillar2 = json.loads(r2.stdout)

        r3_nom = run_bin(p3_bin)
        if r3_nom.returncode != 0:
            raise RuntimeError(f"Pillar 3 nominal failed (rc={r3_nom.returncode}): {r3_nom.stderr}\n{r3_nom.stdout}")
        p3_nominal = json.loads(r3_nom.stdout)

        r3_kroot = run_bin(p3_bin, ["--kill-root"])
        p3_kill_root = json.loads(r3_kroot.stdout)
        if r3_kroot.returncode != 2:
            raise RuntimeError(f"Kill-root expected rc=2, got rc={r3_kroot.returncode}")

        r3_ktape = run_bin(p3_bin, ["--kill-tape"])
        p3_kill_tape = json.loads(r3_ktape.stdout)
        if r3_ktape.returncode != 3:
            raise RuntimeError(f"Kill-tape expected rc=3, got rc={r3_ktape.returncode}")

        # Independent Python SHA-256 cross-check of Pillar 3 digest.
        tape_init = splitmix64_tape(0x20261218C0DE0001, 4096)
        h = hashlib.sha256()
        h.update(tape_init)
        for inst in pillar1["instances"]:
            rec = bytes([
                inst["b"] & 0xFF,
                inst["h"] & 0xFF,
                inst["cat_root"] & 0xFF,
                1 if inst["tape_restored"] else 0,
            ])
            h.update(rec)
        py_sha256 = h.hexdigest()
        sha_match = (py_sha256 == p3_nominal["sha256_digest"])
        if not sha_match:
            raise RuntimeError(f"SHA-256 mismatch: C={p3_nominal['sha256_digest']} vs Py={py_sha256}")

        # Evaluate explicit crossing criteria.
        exact_all = (
            pillar1["root_matches"] == pillar1["total_instances"]
            and pillar1["parity_matches"] == pillar1["total_instances"]
            and pillar1["tape_restored"] == pillar1["total_instances"]
        )
        b16_row = [row for row in pillar2["scaling"] if row["b"] == 16][0]
        s_cat_poly = (b16_row["ratio_s_cat_vs_b2"] <= 2.0)
        h6_row = [row for row in pillar1["instances"] if row["b"] == 8 and row["h"] == 6][0]
        t_eval_poly = (h6_row["ratio_vs_dh"] <= 4.0)
        crossing_achieved = bool(exact_all and s_cat_poly and t_eval_poly)

        summary = {
            "moonshot_branch": "c_wall_2_multitape",
            "core_target": "C-Wall 3 (Composite-Modulus Z_6 Matching-Vector PIR Catalytic TreeEval on General Random-Oracle Gate Tables)",
            "branch_status": "OPEN",
            "research_gate": "diagnostic research audit only",
            "crossing_achieved": crossing_achieved,
            "crossing_target": (
                "Break both the Omega(4^h) uncomputation cliff and Cook-Mertz's O(log h * log log h) "
                "clean-space overhead on general random-oracle gate tables (g_u: {0,1}^{d*b} -> {0,1}^b) "
                "using composite-modulus Z_6 MV-PIR catalytic evaluation, achieving S_clean = O(b + h), "
                "T_eval = poly(n), and S_cat = poly(b, h) (compressing below exp(O(sqrt(b))))."
            ),
            "obstruction_summary": (
                "Two compounding barriers prevent crossing: (1) Grolmusz Z_6 matching-vector dimension "
                "m_mv(N) for N = 2^(2b) scales as exp(Theta(sqrt(b * log b))) rather than poly(b) "
                "(e.g., S_cat = 3*m_mv compresses below one-hot 2^(2b) at b=4,6,8, yet grows to "
                "~10^7+ bits at b=16 vs. b^2=256), and truncating Z_6 MV dimension below the Grolmusz "
                "bound destroys the matching-vector inner-product separation and collapses random-oracle "
                "gate PIR soundness; (2) without algebraic linearity across general random-oracle gates, "
                "reversible catalytic evaluation still pays the Omega(4^h) uncomputation cliff "
                "(T_eval(h) = (4^(h+1) - 1) / 3)."
            ),
            "sha256_digest": p3_nominal["sha256_digest"],
            "python_sha256_cross_check_match": sha_match,
            "kill_controls": {
                "nominal_rc": r3_nom.returncode,
                "kill_root_rc": r3_kroot.returncode,
                "kill_tape_rc": r3_ktape.returncode,
            },
            "pillar1": pillar1,
            "pillar2": pillar2,
            "pillar3": {
                "nominal": p3_nominal,
                "kill_root": p3_kill_root,
                "kill_tape": p3_kill_tape,
            },
        }

        out_path = os.path.join(here, "wall3_matching_vector_pir_treeeval_summary.json")
        with open(out_path, "w", encoding="ascii") as f:
            json.dump(summary, f, indent=2)
            f.write("\n")

        print(f"OK: crossing_achieved={crossing_achieved} sha256={py_sha256} kill_rc=({r3_kroot.returncode},{r3_ktape.returncode})")
        return 0
    finally:
        for b in binaries:
            if os.path.exists(b):
                os.remove(b)


if __name__ == "__main__":
    sys.exit(main())
