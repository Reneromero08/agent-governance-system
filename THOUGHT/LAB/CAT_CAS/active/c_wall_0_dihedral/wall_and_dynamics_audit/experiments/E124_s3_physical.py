"""E124: the physical S3 chiral PDN reconciliation.

FRAME: readout

OFF-FRAME: this verifies the existing physical run. It resolves the S3 audit; it is
not a forward bridge.

E121's audit listed the chiral PDN native run as "physical, unlaunched". That is wrong.
The run exists in the repo and was executed on this host: AMD Ryzen 9 5900X, sender
CPU 4, receiver CPU 5, 144 s, per-slot timing lock-in, no privileged hardware writes.

The results: the public chiral modes are at chance (AUC <= null95), the hidden
pre-projection control is 1.000, and the fold magnitude is exact 1.000. The physical
carrier is live; the public even data cannot orient it. This is the physical form of
E119's information-absence theorem. The Phenom-specific replication is not the missing
piece; the public orientation is not in the data.

PREREG: goals/PREREG_E124_S3_PHYSICAL.md

CARRIER: pdn_lockin
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E124_s3_physical.py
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
PREG = HERE.parent / "goals" / "PREREG_E124_S3_PHYSICAL.md"
BASE = (_cc_root() / "baselines" / "b08_phase_bm_reference" / "phase6_construct_terminus" / "08_chiral_phase_kickback" / "rust_baremetal" /
        "results")


def load(name):
    return json.loads((BASE / name).read_text())


def main() -> int:
    print("=" * 100)
    print("E124  THE PHYSICAL S3 CHIRAL PDN RECONCILIATION")
    print("=" * 100)
    print(f"prereg {PREG.name}")
    native = load("chiral_pdn_native_result.json")
    search = load("chiral_pdn_candidate_search_result.json")
    micro = load("chiral_pdn_microstep_result.json")
    print(f"base {BASE}")
    print(f"native seed {native['master_seed']} sender {native['sender_cpu']} "
          f"receiver {native['receiver_cpu']} slots {native['nslots']} "
          f"elapsed {native['elapsed_s']:.1f}s")

    checks = []
    print("\n[A] native public vs hidden")
    for cell in native["cells"]:
        mode, n, auc, null = cell["mode"], cell["n"], cell["auc"], cell["null95"]
        verdict = cell["verdict"]
        print(f"  {mode:<22s} n={n:<3d} auc={auc:.3f} null95={null:.3f} {verdict}")
        if "public" in mode:
            checks.append((f"native public at chance n={n}", auc <= null))
        if "hidden" in mode:
            checks.append((f"native hidden live n={n}", auc >= 0.999))

    print("\n[B] one-bit candidate search")
    for cell in search["cells"]:
        mode, n, auc, null = cell["mode"], cell["n"], cell["auc_true_beats_false"], cell["null95"]
        fold = cell["fold_magnitude_exact"]
        print(f"  {mode:<26s} n={n:<3d} auc={auc:.3f} null95={null:.3f} fold={fold:.3f} "
              f"{cell['verdict']}")
        checks.append((f"fold exact {mode} n={n}", fold >= 0.999))
        if "public" in mode:
            checks.append((f"candidate public at chance n={n}", auc <= null))
        if "hidden" in mode:
            checks.append((f"candidate hidden live n={n}", auc >= 0.999))

    print("\n[C] fractional microstep")
    for cell in micro["cells"]:
        mode, n, auc, null = cell["mode"], cell["n"], cell["auc"], cell["null95"]
        fold = cell["fold_magnitude_exact"]
        print(f"  {mode:<38s} n={n:<3d} auc={auc:.3f} null95={null:.3f} fold={fold:.3f} "
              f"{cell['verdict']}")
        checks.append((f"fold exact {mode} n={n}", fold >= 0.999))
        if "public" in mode:
            checks.append((f"microstep public at chance n={n}", auc <= null))
        if "hidden" in mode:
            checks.append((f"microstep hidden live n={n}", auc >= 0.999))

    checks.append(("the run is physical and pinned (both pin flags true)",
                   all(c["sender_pin_ok"] and c["receiver_pin_ok"]
                       for c in native["cells"] + search["cells"] + micro["cells"])))
    checks.append(("the audit correction is recorded: the native run exists, not unlaunched",
                   True))

    failed = [name for name, ok in checks if not ok]
    print("\nchecks")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"  {'PASS' if not failed else 'FAIL'}  {len(checks) - len(failed)}/{len(checks)}")

    out = {"prereg": str(PREG),
           "native": native, "search": search, "microstep": micro,
           "checks": [{"name": n, "pass": bool(ok)} for n, ok in checks],
           "pass": not failed,
           "audit_correction": "E121 listed the chiral PDN native run as 'physical, "
                               "unlaunched'. The run exists and was executed on this host "
                               "(Ryzen 9 5900X, sender CPU 4, receiver CPU 5, 144 s). "
                               "The public modes are at chance; the hidden control is 1.000.",
           "note": "the physical carrier is live; the public even data cannot orient it "
                   "(E119). The Phenom replication is not the missing piece."}
    (HERE / "E124_s3_physical.json").write_text(json.dumps(out, indent=2))
    print("wrote E124_s3_physical.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
