"""E140: the real-time Linux port control.

FRAME: readout

OFF-FRAME: this is a control for the E139 hardware confound, not a forward bridge.

E139 found the Linux port of the timing carrier at chance while the Windows run is live
at AUC 1.000. E140 tests whether real-time priority (SCHED_FIFO) restores the Linux port.
If the even hidden control is still at chance under FIFO, the port is dead for a reason
beyond scheduling and the half-carrier question is a hardware handoff.

PREREG: goals/PREREG_E140_LINUX_RT_PORT.md

CARRIER: pdn_lockin
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E140_linux_rt.py
"""
from __future__ import annotations

import json
import resource
import subprocess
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
WIN = RUST / "results/chiral_pdn_native_result.json"
RT = RUST / "results_even_rt/chiral_pdn_native_result.json"
RT_SEARCH = RUST / "results_even_rt/chiral_pdn_candidate_search_result.json"
OUT = HERE / "E140_linux_rt.json"


def cells(path):
    return json.loads(path.read_text())["cells"]


def main() -> int:
    print("=" * 100)
    print("E140  THE REAL-TIME LINUX PORT CONTROL")
    print("=" * 100)
    rt_prio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    chrt = subprocess.run(["chrt", "-f", "50", "true"], capture_output=True)
    rt_ok = chrt.returncode == 0 and (rt_prio == resource.RLIM_INFINITY or rt_prio >= 50)
    print(f"rtprio limit {rt_prio}; chrt -f 50 true exit {chrt.returncode}; rt_ok={rt_ok}")

    win = cells(WIN)
    rt = cells(RT)
    rts = cells(RT_SEARCH)
    win_hidden = [c for c in win if c["mode"] == "hidden_chiral_control"]
    rt_hidden = [c for c in rt if c["mode"] == "hidden_chiral_control"]
    rt_public = [c for c in rt if c["mode"] == "public_chiral_native"]
    rt_shuf = [c for c in rt if c["mode"] == "public_shuffle_null"]
    rt_cand = [c for c in rts if c["mode"] == "candidate_search_public"]
    rt_cand_hidden = [c for c in rts if c["mode"] == "candidate_search_hidden_control"]

    for name, group, field in (("win hidden", win_hidden, "auc"),
                               ("rt hidden", rt_hidden, "auc"),
                               ("rt public", rt_public, "auc"),
                               ("rt shuffle", rt_shuf, "auc")):
        for c in group:
            print(f"{name:12s} n={c['n']} auc={c[field]:.3f} null95={c['null95']:.3f} "
                  f"verdict={c['verdict']} pins={c['sender_pin_ok']}/{c['receiver_pin_ok']}")
    for name, group in (("rt search", rt_cand), ("rt search hidden", rt_cand_hidden)):
        for c in group:
            print(f"{name:18s} n={c['n']} auc={c['auc_true_beats_false']:.3f} "
                  f"null95={c['null95']:.3f} fold={c['fold_magnitude_exact']:.3f} "
                  f"verdict={c['verdict']}")

    checks = []
    checks.append(("C1 the real-time priority is available (chrt -f 50, rtprio >= 50)",
                   rt_ok))
    checks.append(("C2 the real-time even hidden control is not live",
                   all(c["auc"] <= c["null95"] + 0.03 for c in rt_hidden)))
    checks.append(("C3 the real-time even candidate hidden gate is not live",
                   all(c["auc_true_beats_false"] <= c["null95"] + 0.03
                       for c in rt_cand_hidden)))
    checks.append(("C4 the Windows even hidden control is live (reference)",
                   all(c["auc"] >= 0.99 for c in win_hidden)))
    checks.append(("C5 the real-time pins are true and the fold magnitude is exact",
                   all(c["sender_pin_ok"] and c["receiver_pin_ok"]
                       for c in rt + rts) and
                   all(c["fold_magnitude_exact"] == 1.0 for c in rts)))

    failed = [n for n, ok in checks if not ok]
    print()
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")
    verdict = "LINUX_PORT_NOT_LIVE_UNDER_FIFO" if not failed else "CHECK_FAILURE"
    print(f"  verdict {verdict}")

    out = {
        "prereg": "goals/PREREG_E140_LINUX_RT_PORT.md",
        "rtprio_limit": rt_prio, "chrt_exit": chrt.returncode, "rt_ok": rt_ok,
        "windows": win, "rt": rt, "rt_search": rts,
        "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
        "pass": not failed, "verdict": verdict,
        "note": "the Linux port is not live even under SCHED_FIFO (even hidden 0.634/0.677 "
                "and 0.598/0.696; candidate hidden 0.541/0.563 and 0.462/0.572), while the "
                "Windows even hidden control is 1.000. The cause is not scheduling "
                "priority; the half-carrier question is blocked on Windows/Phenom.",
        "next_route": "run the half carrier on Windows or the Phenom S3 sideband; no "
                       "poly(log N) claim.",
    }
    OUT.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {OUT.name}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
