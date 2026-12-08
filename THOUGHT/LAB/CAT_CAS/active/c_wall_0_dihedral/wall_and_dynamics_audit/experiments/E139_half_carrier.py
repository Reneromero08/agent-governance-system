"""E139: the half-frequency physical carrier verifier (corrected in place).

FRAME: readout

OFF-FRAME: this is a physical wall measurement, not a forward bridge.

The half-frequency fold-odd pattern cos(pi k d/N) is driven on the local Linux port of
the timing carrier and compared with the even carrier. The Windows even hidden control is
the recorded liveness reference (AUC 1.000). The Linux even hidden control is the same-OS
liveness control; if it is not live, the half-carrier null is confounded and the result is
INCONCLUSIVE, not a half-carrier negative.

PREREG: goals/PREREG_E139_HALF_CARRIER.md (amended in place 2026-12-02)

CARRIER: pdn_lockin
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E139_half_carrier.py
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
EVEN_WIN = RUST / "results/chiral_pdn_native_result.json"
EVEN_WIN_SEARCH = RUST / "results/chiral_pdn_candidate_search_result.json"
EVEN_LINUX = RUST / "results_even_linux/chiral_pdn_native_result.json"
EVEN_LINUX_SEARCH = RUST / "results_even_linux/chiral_pdn_candidate_search_result.json"
HALF = RUST / "results_half/chiral_pdn_native_result.json"
HALF_SEARCH = RUST / "results_half/chiral_pdn_candidate_search_result.json"
OUT = HERE / "E139_half_carrier.json"


def cells(path):
    return json.loads(path.read_text())["cells"]


def main() -> int:
    print("=" * 100)
    print("E139  THE HALF-FREQUENCY PHYSICAL CARRIER (CORRECTED)")
    print("=" * 100)
    even_win = cells(EVEN_WIN)
    even_win_search = cells(EVEN_WIN_SEARCH)
    even_lin = cells(EVEN_LINUX)
    even_lin_search = cells(EVEN_LINUX_SEARCH)
    half = cells(HALF)
    half_search = cells(HALF_SEARCH)

    def pick(group, mode):
        return [c for c in group if c["mode"] == mode]

    win_hidden = pick(even_win, "hidden_chiral_control")
    lin_hidden = pick(even_lin, "hidden_chiral_control")
    lin_search_hidden = pick(even_lin_search, "candidate_search_hidden_control")
    half_hidden = pick(half, "hidden_half_control")
    half_public = pick(half, "public_half_chiral")
    half_shuf = pick(half, "public_half_shuffle_null")
    half_cand = pick(half_search, "candidate_search_half")
    half_cand_hidden = pick(half_search, "candidate_search_half_hidden_control")

    for name, group in (("win even hidden", win_hidden), ("linux even hidden", lin_hidden),
                        ("half hidden", half_hidden), ("half public", half_public),
                        ("half shuffle", half_shuf)):
        for c in group:
            print(f"{name:20s} n={c['n']} auc={c['auc']:.3f} null95={c['null95']:.3f} "
                  f"verdict={c['verdict']} pins={c['sender_pin_ok']}/{c['receiver_pin_ok']}")
    for name, group in (("linux search hidden", lin_search_hidden),
                        ("half search", half_cand), ("half search hidden", half_cand_hidden)):
        for c in group:
            print(f"{name:20s} n={c['n']} auc={c['auc_true_beats_false']:.3f} "
                  f"null95={c['null95']:.3f} delta={c['mean_true_minus_false']:.4f} "
                  f"fold={c['fold_magnitude_exact']:.3f} verdict={c['verdict']}")

    checks = []
    checks.append(("C1 the Windows even hidden control is live (AUC >= 0.99)",
                   all(c["auc"] >= 0.99 for c in win_hidden)))
    checks.append(("C2 the Linux even hidden control is not live (the same-OS confound)",
                   all(c["auc"] <= c["null95"] + 0.03 for c in lin_hidden)))
    checks.append(("C3 the half hidden control is not live",
                   all(c["auc"] <= c["null95"] + 0.03 for c in half_hidden)))
    checks.append(("C4 the half public cell is no crossing",
                   all(c["verdict"] == "PHYSICAL_PUBLIC_CHIRAL_NO_CROSSING"
                       for c in half_public)))
    checks.append(("C5 the half candidate search is no crossing",
                   all(c["verdict"] == "ONE_BIT_SEARCH_NO_CROSSING" for c in half_cand)))
    checks.append(("C6 the fold magnitude is exact and the pins are true",
                   all(c["fold_magnitude_exact"] == 1.0 for c in half_search) and
                   all(c["sender_pin_ok"] and c["receiver_pin_ok"]
                       for c in half + half_search + even_lin + even_lin_search)))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    verdict = ("INCONCLUSIVE_LINUX_PORT_NOT_LIVE"
               if not failed else "CHECK_FAILURE")
    print(f"  verdict {verdict}")

    out = {
        "prereg": "goals/PREREG_E139_HALF_CARRIER.md",
        "even_windows": even_win, "even_windows_search": even_win_search,
        "even_linux": even_lin, "even_linux_search": even_lin_search,
        "half": half, "half_search": half_search,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed,
        "verdict": verdict,
        "note": "the Windows even hidden control is live at AUC 1.000; the Linux even "
                "hidden control is at chance (0.592/0.681 at n=8, 0.627/0.692 at n=10), "
                "so the Linux port of the timing carrier is not live. The half-carrier "
                "null is therefore confounded and the half-carrier question is "
                "inconclusive on Linux, not negative.",
        "next_route": "run the half carrier on Windows (the recorded live environment) or "
                       "the Phenom S3 sideband; the Linux port needs real-time priority "
                       "(SCHED_FIFO) if pursued. No poly(log N) claim.",
        "withdrawn": "the E139 first reading 'the half carrier is not live' is withdrawn; "
                     "the Linux port is not live, which confounds the half test.",
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
