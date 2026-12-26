"""Launch a registered verification task from the Lab. Never forward arbitrary driver arguments."""
import argparse
from pathlib import Path
import shlex
import sys

from _lib.env_paths import lab_root
from _lib.runtime import Target, launch, preflight
from _lib.runtime.packages import package_plan

CATOS = "_tools.catos_replay"
PROOFS = "_tools.proof_replay"
WITNESS = "_tools.witness_replay"
TARGETS = {
    "templates": Target("_tools.templates.run", "synthetic measurement, proof, paired, blind, figure and HOLO preview",
                        ("preview",), ("PIL",), lean=True),
    "catos": Target(CATOS, "21 CatOS version sets, pinned inputs only"),
    "catos-lean": Target(CATOS, "21 CatOS sets, strict originals and separate companions",
                         ("--lean", "--companions"), lean=True, build=True),
    "catos-measurements": Target(CATOS, "443-446 measurement callbacks and Lean",
                                 ("--measurements",), ("numpy",), lean=True),
    "qcat": Target(PROOFS, "QCAT Wave 1 measurements and Lean", ("qcat",), ("numpy",), lean=True),
    "qcat2": Target(PROOFS, "QCAT Wave 2 measurements and Lean", ("qcat2",), ("numpy",), lean=True),
    "qcat-proofs": Target("_tools.qcat_proofs", "QCAT Waves 1-11 complete Lean axiom lists", lean=True),
    "formalgen-pair": Target("_tools.formalgen_replay", "two pinned 253 receipts from saved inputs", lean=True),
    "figure": Target("_tools.figure_replay", "Hidden Euler archived PNG byte comparison", packages=("PIL",)),
    "eigen": Target(PROOFS, "Eigen Buddy Boundary Law v5 proof", ("eigen",), lean=True),
    "compass-records": Target("_tools.compass_records", "nine Compass envelope and restoration replays",
                              packages=("numpy",)),
    "locked": Target("_tools.locked_proofs", "Climb statement lock and negative control", lean=True),
    "proof-guards": Target("_tools.proof_guards", "13 Compass drivers and 57 lock mutations", lean=True),
    "measurements": Target("_tools.measurement_replay", "observer and Picard measurement bytes"),
    "guests": Target("_tools.guest_replay", "pinned observer sources and offline serial checks"),
    "compass-tapes": Target("_tools.compass_tapes", "offline tape digest checks for Compass Waves 26D-35"),
    "d07-preflight": Target("_tools.d07_replay", "offline D07 schedule and recorded preflight checks"),
    "native-holo": Target("_tools.holo_native", "HFS4 and HFS5 full native audits", packages=("numpy",), build=True),
    "prediction-inputs": Target("_tools.prediction_replay", "Compass schools 58-61 full seal and input check"),
    "result-checks": Target("_tools.result_replay", "QCAT measurements and historical CatOS manifest pins"),
    "holo-history": Target("_tools.holo_history", "pinned HFS5 generations and heads", packages=("numpy",)),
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
    cat = actions.add_parser("cat-input", allow_abbrev=False, help="resolve a CAT_CAS input without running a driver")
    cat.add_argument("path")
    cat.add_argument("--sha256")
    seals = actions.add_parser("seals", help="check ledger paths and registered external consumers before editing")
    seals.add_argument("paths", nargs="+", help="Lab-relative file names to check")
    starter = actions.add_parser("scaffold", allow_abbrev=False, help="preview a shared Lab starter")
    from _tools.scaffold import RECIPES
    starter.add_argument("kind", choices=tuple(RECIPES))
    starter.add_argument("path", type=Path, help="new package under an existing research lane")
    starter.add_argument("--like", help="review helpers in this committed Lab driver without importing it")
    starter.add_argument("--create", action="store_true", help="write only to a new folder")
    actions.add_parser("list", help="show reviewed tasks without importing drivers")
    imports = actions.add_parser("imports", help="check a module path and print its command without running it")
    imports.add_argument("path", type=Path, help="Lab-relative Python file")
    check = actions.add_parser("check", help="probe required modules and Lean without a replay")
    check.add_argument("name", choices=TARGETS)
    run = actions.add_parser("run", help="run one registered task", allow_abbrev=False)
    run.add_argument("name", choices=TARGETS)
    run.add_argument("--build-dir", type=Path, help="disk-backed Scratch for build targets")
    args = parser.parse_args(argv)
    if args.action == "cat-input":
        from _lib.runtime.cat_cas import resolve_input
        try:
            print(resolve_input(args.path, expected=args.sha256).relative_to(lab_root()))
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    if args.action == "seals":
        from _tools.lab_drift import ledger_check
        try:
            matches = ledger_check(args.paths)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        for name, src in matches:
            print(f"Sealed input {name} in {src}")
        if matches:
            print("Keep the original bytes. Use a separate module for new behavior.")
            return 1
        print("No named input in local ledgers, legacy Scientist records or registered external consumers. "
              "Also check the board and active plans.")
        return 0
    if args.action == "scaffold":
        from _tools.scaffold import scaffold
        try:
            scaffold(args.kind, args.path, create=args.create, like=args.like)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        return 0
    if args.action == "list":
        for name, spec in TARGETS.items():
            needs = [*spec.packages]
            if spec.lean:
                needs.append("Lean 4.37.1")
            if spec.build:
                needs.append("--build-dir")
            print(f"{name:20} {spec.purpose}" + (f" [{', '.join(needs)}]" if needs else ""))
        return 0
    if args.action == "imports":
        try:
            argv, origins = package_plan(lab_root(), args.path)
        except (OSError, SyntaxError, ValueError, ImportError) as exc:
            print(f"Import check failed: {exc}", file=sys.stderr)
            return 1
        for name, path in sorted(origins.items()):
            print(f"{name} -> {path}")
        print("Static Lab import closure checked. Driver not run. From the Lab root use")
        print(shlex.join(argv))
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
