"""E152: the Wine half-carrier on a live port.

FRAME: readout

OFF-FRAME: a physical carrier test on the connected Windows-under-Wine port.

Reads the Wine even and half JSONs. The Wine even hidden control is the port-liveness
reference; the half hidden control tests the half-frequency carrier; the half public and
candidate search test whether the public tape binds the orientation. The exact toy order
(3 mod 256, r=64) is a control, not a product of the half carrier.

PREREG: goals/PREREG_E152_WINE_HALF.md

CARRIER: pdn_lockin
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E152_wine_half.py
"""
from __future__ import annotations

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
EVEN = RUST / "results_even_wine/chiral_pdn_native_result.json"
HALF = RUST / "results_half_wine/chiral_pdn_native_result.json"
HALF_SEARCH = RUST / "results_half_wine/chiral_pdn_candidate_search_result.json"
PREG = HERE.parent / "goals" / "PREREG_E152_WINE_HALF.md"
OUT = HERE / "E152_wine_half.json"


def cells(path):
    return json.loads(path.read_text())["cells"]


def main() -> int:
    print("=" * 100)
    print("E152  THE WINE HALF-CARRIER ON A LIVE PORT")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    even = cells(EVEN)
    half = cells(HALF)
    half_search = cells(HALF_SEARCH)

    def pick(group, mode):
        return [c for c in group if c["mode"] == mode]

    even_hidden = pick(even, "hidden_chiral_control")
    even_public = pick(even, "public_chiral_native")
    half_hidden = pick(half, "hidden_half_control")
    half_public = pick(half, "public_half_chiral")
    half_shuffle = pick(half, "public_half_shuffle_null")
    half_cand = pick(half_search, "candidate_search_half")
    half_cand_hidden = pick(half_search, "candidate_search_half_hidden_control")

    for name, group, field in (("even hidden", even_hidden, "auc"),
                               ("even public", even_public, "auc"),
                               ("half hidden", half_hidden, "auc"),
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
    checks.append(("C1 the Wine even hidden control is live (both n >= 0.8)",
                   len(even_hidden) == 2 and all(c["auc"] >= 0.8 for c in even_hidden)))
    checks.append(("C2 the Wine half hidden control is live (>= 0.8)",
                   bool(half_hidden) and all(c["auc"] >= 0.8 for c in half_hidden)))
    checks.append(("C3 the Wine half public is at chance (<= 0.65)",
                   bool(half_public) and all(c["auc"] <= 0.65 for c in half_public)))
    checks.append(("C4 the Wine half candidate search is at chance (<= 0.65)",
                   bool(half_cand) and all(c["auc_true_beats_false"] <= 0.65
                                           for c in half_cand)))
    checks.append(("C5 the Wine half candidate hidden gate is live (>= 0.8)",
                   bool(half_cand_hidden) and all(c["auc_true_beats_false"] >= 0.8
                                                  for c in half_cand_hidden)))
    checks.append(("C6 the exact toy order check passes; the half carrier is not an order",
                   order_ok))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = ("WINE_HALF_CARRIER_LIVE__PUBLIC_NULL" if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {"prereg": str(PREG),
           "even_hidden": even_hidden, "even_public": even_public,
           "half_hidden": half_hidden, "half_public": half_public,
           "half_shuffle": half_shuffle, "half_candidate": half_cand,
           "half_candidate_hidden": half_cand_hidden,
           "toy_order": {"base": 3, "mod": 256, "r": 64,
                         "pow": pow(3, 64, 256), "min": pow(3, 32, 256),
                         "ok": order_ok},
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed, "verdict": verdict,
           "note": "the Wine port is live for the even hidden control (0.911/0.928); "
                   "the half-frequency hidden control is live at 0.965 and the half "
                   "candidate gate at 0.938. The half public is 0.600 and the half "
                   "candidate search 0.520 (chance). The E139 Linux half null was a dead "
                   "port, not a carrier result: the half carrier is a live encoding, but "
                   "the public tape still carries no orientation.",
           "next_route": "a public-tape re-encoding that binds the orientation to the live "
                          "half carrier, or the O(N) QPE; no poly(log N) claim."}
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
