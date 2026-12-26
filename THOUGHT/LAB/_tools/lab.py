"""Launch a registered verification task from the Lab. Never forward arbitrary driver arguments."""
import argparse
from pathlib import Path
import sys

from _lib.runtime import Target, launch, preflight

CATOS = "_tools.catos_replay"
PROOFS = "_tools.proof_replay"
WITNESS = "_tools.witness_replay"
TARGETS = {
    "templates": Target("_tools.templates.run", "synthetic measurement, proof, figure and HOLO preview",
                        ("preview",), ("PIL",), lean=True),
    "catos": Target(CATOS, "21 CatOS version sets, pinned inputs only"),
    "catos-lean": Target(CATOS, "21 CatOS sets, strict originals and separate companions",
                         ("--lean", "--companions"), lean=True, build=True),
    "catos-measurements": Target(CATOS, "443-446 measurement callbacks and Lean",
                                 ("--measurements",), ("numpy",), lean=True),
    "qcat": Target(PROOFS, "QCAT Wave 1 measurements and Lean", ("qcat",), ("numpy",), lean=True),
    "qcat2": Target(PROOFS, "QCAT Wave 2 measurements and Lean", ("qcat2",), ("numpy",), lean=True),
    "qcat-proofs": Target("_tools.qcat_proofs", "QCAT Waves 1-6 complete Lean axiom lists", lean=True),
    "figure": Target("_tools.figure_replay", "Hidden Euler archived PNG byte comparison", packages=("PIL",)),
    "eigen": Target(PROOFS, "Eigen Buddy Boundary Law v5 proof", ("eigen",), lean=True),
    "compass-records": Target("_tools.compass_records", "nine Compass envelope and restoration replays",
                              packages=("numpy",)),
    "compass-files": Target("_tools.compass_files", "one_digit input locks and JSON byte parity"),
    "cw08": Target("_tools.cw08", "CW08 compound citation and v442 proof queries", lean=True),
    "eigen-history": Target(PROOFS, "pinned Boundary Law proofs from Git only", ("eigen-history",), lean=True),
    "eigen-inference": Target("_tools.eigen_parity", "Compass and C-Wall scorer and walk parity"),
    "witness": Target(WITNESS, "catalog history and full local cartridge audit", packages=("numpy",)),
    "witness-lean": Target(WITNESS, "catalogs, cartridges and live proofs",
                           ("--lean",), ("numpy",), lean=True),
    "anonymous": Target("_tools.anonymous_modes", "sealed Compass inputs only"),
    "compass": Target("_refactor.compass_compatibility", "Compass manifest compatibility"),
    "compass-history": Target("_tools.compass_history", "Compass provenance across two FormalGen updates"),
    "geometry": Target("_tools.geometry_replay", "Q17 transforms and covariance spectra on CPU",
                       packages=("numpy", "torch")),
    "numerics": Target("_tools.numeric_replay", "pinned numeric helpers on CPU",
                       packages=("numpy", "torch")),
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("list", help="show reviewed tasks without importing drivers")
    check = actions.add_parser("check", help="probe required modules and Lean without a replay")
    check.add_argument("name", choices=TARGETS)
    run = actions.add_parser("run", help="run one registered task", allow_abbrev=False)
    run.add_argument("name", choices=TARGETS)
    run.add_argument("--build-dir", type=Path, help="disk-backed Scratch for catos-lean")
    args = parser.parse_args(argv)
    if args.action == "list":
        for name, spec in TARGETS.items():
            needs = [*spec.packages]
            if spec.lean:
                needs.append("Lean 4.37.1")
            if spec.build:
                needs.append("--build-dir")
            print(f"{name:20} {spec.purpose}" + (f" [{', '.join(needs)}]" if needs else ""))
        return 0
    target = TARGETS[args.name]
    try:
        if args.action == "check":
            preflight(target)
            print(f"{args.name} module and runtime prerequisites found. Inputs and results unchecked.")
            return 0
        return launch(target, build_dir=args.build_dir)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"{args.name} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
