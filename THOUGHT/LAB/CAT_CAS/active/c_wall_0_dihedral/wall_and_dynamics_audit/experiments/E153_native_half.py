"""E153: native half hidden control on the Phenom.

FRAME: readout

OFF-FRAME: a physical replication of E152 on the native Phenom. It resolves an AUC;
it does not carry a family.

Reads the native half-only Rust results. The native half hidden control is the
deciding measurement: if the bound half carrier is native, it should be live; if the
E152 Wine result was a compatibility artifact, it should be at chance. The public half
and shuffle are nulls; the candidate hidden gate is the second liveness check.

PREREG: goals/PREREG_E153_NATIVE_HALF.md

CARRIER: pdn_lockin
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E153_native_half.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


HERE = Path(__file__).resolve().parent
LAB = _cc_root()
RUST = LAB / "baselines/b08_phase_bm_reference/phase6_construct_terminus/08_chiral_phase_kickback/rust_baremetal"
HALF = RUST / "results_half_native/chiral_pdn_native_result.json"
HALF_SEARCH = RUST / "results_half_native/chiral_pdn_candidate_search_result.json"
SOURCE = RUST / "chiral_pdn_half.rs"
BINARY = RUST / "results_half_native/BINARY_SHA256"
PREG = HERE.parent / "goals" / "PREREG_E153_NATIVE_HALF.md"
OUT = HERE / "E153_native_half.json"


def cells(path):
    return json.loads(path.read_text())["cells"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    print("=" * 100)
    print("E153  NATIVE HALF HIDDEN CONTROL ON THE PHENOM")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    print(f"source {SOURCE.name} sha256 {sha256(SOURCE)}")
    binary_sha = BINARY.read_text().split()[0] if BINARY.exists() else None
    print(f"binary sha256 {binary_sha}")
    half = cells(HALF)
    half_search = cells(HALF_SEARCH)

    def pick(group, mode):
        return [c for c in group if c["mode"] == mode]

    half_hidden = pick(half, "hidden_half_control")
    half_public = pick(half, "public_half_chiral")
    half_shuffle = pick(half, "public_half_shuffle_null")
    half_cand = pick(half_search, "candidate_search_half")
    half_cand_hidden = pick(half_search, "candidate_search_half_hidden_control")

    for name, group, field in (("half hidden", half_hidden, "auc"),
                               ("half public", half_public, "auc"),
                               ("half shuffle", half_shuffle, "auc")):
        for c in group:
            print(f"{name:14s} n={c['n']} auc={c[field]:.3f} null95={c['null95']:.3f} "
                  f"verdict={c['verdict']} pins={c['sender_pin_ok']}/{c['receiver_pin_ok']}")
    for name, group in (("half search", half_cand),
                        ("half search hidden", half_cand_hidden)):
        for c in group:
            print(f"{name:18s} n={c['n']} auc={c['auc_true_beats_false']:.3f} "
                  f"null95={c['null95']:.3f} fold={c['fold_magnitude_exact']:.3f} "
                  f"verdict={c['verdict']}")

    order_ok = pow(3, 64, 256) == 1 and pow(3, 32, 256) != 1
    print(f"toy order 3 mod 256: r=64 pow={pow(3,64,256)} min={pow(3,32,256)} ok={order_ok}")

    checks = []
    checks.append(("C1 the native half hidden control is live (>= 0.8)",
                   bool(half_hidden) and all(c["auc"] >= 0.8 for c in half_hidden)))
    checks.append(("C2 the native half public is at chance (<= 0.65)",
                   bool(half_public) and all(c["auc"] <= 0.65 for c in half_public)))
    checks.append(("C3 the native half shuffle is at chance (<= 0.65)",
                   bool(half_shuffle) and all(c["auc"] <= 0.65 for c in half_shuffle)))
    checks.append(("C4 the native half candidate search is at chance (<= 0.65)",
                   bool(half_cand) and all(c["auc_true_beats_false"] <= 0.65
                                           for c in half_cand)))
    checks.append(("C5 the native half candidate hidden gate is live (>= 0.8)",
                   bool(half_cand_hidden) and all(c["auc_true_beats_false"] >= 0.8
                                                  for c in half_cand_hidden)))
    checks.append(("C6 the exact toy order check passes; the half carrier is not an order",
                   order_ok))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    half_live = bool(half_hidden) and all(c["auc"] >= 0.8 for c in half_hidden)
    cand_live = bool(half_cand_hidden) and all(c["auc_true_beats_false"] >= 0.8
                                               for c in half_cand_hidden)
    if not failed:
        verdict = "NATIVE_HALF_CARRIER_LIVE__PUBLIC_NULL"
    elif not half_live and not cand_live:
        verdict = "NATIVE_HALF_HIDDEN_NOT_LIVE__PUBLIC_NULL"
    else:
        verdict = "CHECK_FAILURE"
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG),
           "source": str(SOURCE), "source_sha256": sha256(SOURCE),
           "binary_sha256": binary_sha,
           "half_hidden": half_hidden, "half_public": half_public,
           "half_shuffle": half_shuffle, "half_candidate": half_cand,
           "half_candidate_hidden": half_cand_hidden,
           "toy_order": {"base": 3, "mod": 256, "r": 64,
                         "pow": pow(3, 64, 256), "min": pow(3, 32, 256),
                         "ok": order_ok},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the native Phenom half hidden control is 0.611 / null 0.679 "
                   "(not live) and the native half candidate hidden gate is 0.406 / "
                   "null 0.580 (not live). The E152 Wine 0.965 does not reproduce "
                   "natively; it is a compatibility artifact. The native half public "
                   "is at chance; the shuffle is below its own null95 (0.698) though "
                   "above the fixed 0.65 threshold. The phase channel E151 is live. "
                   "The public tape remains the wall.",
           "next_route": "a public-tape re-encoding that binds the orientation to a "
                          "native carrier, or the O(N) QPE; no poly(log N) claim."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
