"""Verify CatOS 4.26-4.46 without running the historical result writers."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile

from _lib import lean_replay
from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes, compare_blocks, decode
from _refactor.local_paths import local_path
from _tools import catos_companions

LAB = lab_root()
FRONTIER = LAB / "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier"
PINS = Path(__file__).with_name("catos_frontier.sha256")
VERSIONS = range(426, 447)
BRIDGE = "catos_v438_neon_cross_import_bridge.lean"
NEON = "EIGEN_HOLO/holo/container/boundary_law_v5.lean"
V438 = "3c2481cfbbc6018f50d53f1d3f645075b0e53d08"
HARNESS = "CAT_CAS/active/c_wall_2_multitape/moonshot_core/core_wall2_harness.py"
# Only the reviewed, deterministic callbacks. Never call main(), which writes
# results, or the original Lean wrappers, which depend on a personal path.
CALLBACKS = {
    443: ("run_part1_subgroup_and_p1", "run_part2_s5_and_cuts", "run_part3_r2_vs_r3_and_controls"),
    444: ("run_part1_telescoping_verification", "run_part2_s5_spectral_audit"),
    445: ("run_part1_acyclic_t_quarter_vs_cyclic_s5", "run_part2_live_cook_mertz_f17",
          "run_part3_multicut_and_multilinear"),
    446: ("run_part1_genus1_monodromy_and_hamiltonian", "run_part2_ddim_hypercube_ca",
          "run_part3_balanced_separator_catalytic_dageval"),
}


def pins():
    """Read the reviewed 45a5bc9e9 inputs, independent of later frontier additions."""
    entries = {}
    for line in PINS.read_text(encoding="ascii").splitlines():
        digest, relative = line.split("  ", 1)
        if relative == HARNESS:
            name = relative
        else:
            name = str(Path(relative).relative_to(FRONTIER.relative_to(LAB)))
            if Path(name).name != name:
                raise ValueError(f"Unexpected frontier path: {relative}")
        if name in entries or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid CatOS pin for {name}")
        entries[name] = digest
    if len(entries) != 65 or HARNESS not in entries:
        raise ValueError("Incomplete CatOS pin set")
    return entries


def read_checked(path, digest):
    try:
        return checked_bytes(path, digest)
    except ValueError as error:
        raise ValueError(f"Changed CatOS input: {path}") from error


def suite(version, entries):
    files = {name: read_checked(local_path(FRONTIER, name), digest)
             for name, digest in entries.items() if f"_v{version}" in name}
    driver, = [name for name in files if name.endswith(".py")]
    result, = [name for name in files if name.endswith("_results.json")]
    proof, = [name for name in files if name.endswith(".lean") and name != BRIDGE]
    if len(files) != 3 + (version == 438) or (BRIDGE in files) != (version == 438):
        raise ValueError(f"Unexpected v{version} files")
    receipt = decode(files[result])
    if version <= 441 and receipt.get("passed") is not True:
        raise ValueError(f"Failed v{version} receipt")
    if version in CALLBACKS:
        check_record(receipt, proof, files[proof])
    return driver, receipt, proof, files


def check_record(receipt, name, proof):
    """The newest receipts have no overall passed field. Check the actual counters."""
    record, = [v for k, v in receipt.items() if k.endswith("_lean_4371_verification")]
    if (record["lean_sha256"] != sha256(proof).hexdigest()
            or record["lean_file"] != str((FRONTIER / name).relative_to(LAB.parents[1]))
            or record["bytes"] != len(proof) or not proof.isascii()
            or record["non_ascii_bytes"] or record["exit_code"] or record["has_sorryAx"]
            or record["has_warnings_or_errors"] or record["theorem_count"] != 10
            or len(record["axioms"]) != 10):
        raise ValueError(f"Failed Lean receipt for {name}")

    def counters(obj):
        if isinstance(obj, list):
            for row in obj:
                counters(row)
        if isinstance(obj, dict):
            for key, value in obj.items():
                if ("errors" in key or key == "mismatches") and value:
                    raise ValueError(f"Nonzero counter {key}")
                if key.startswith("exhaustive_120_") and key.endswith("_pass"):
                    if value != obj["tapes_checked"]:
                        raise ValueError(f"Incomplete tape check {key}")
                counters(value)
    counters(receipt)


def bridge_build(parent):
    if parent is None:
        raise ValueError("v438 needs --build-dir pointing to a disk-backed scratch allocation")
    folder = parent.resolve(strict=True)
    fs = subprocess.check_output(["stat", "-f", "-c", "%T", "--", str(folder)], text=True).strip()
    if fs in ("tmpfs", "ramfs") or folder.is_relative_to(LAB.parents[1]):
        raise ValueError("v438 build directory must be outside the repo on disk")
    return Path(tempfile.mkdtemp(prefix="catos-438-", dir=folder))


def verify_lean(version, receipt, proof, files, binary, build_dir):
    build = bridge_build(build_dir) if version == 438 else None
    names = lean_replay.check(binary, files[proof], imports=build,
                              output=Path(proof).stem if build else None)
    if version in CALLBACKS:
        record, = [v for k, v in receipt.items() if k.endswith("_lean_4371_verification")]
        if [line.split("'")[1] for line in record["axioms"]] != names:
            raise ValueError(f"Expected the exact ten recorded declarations for {proof}")
    if build:
        bridge = receipt["pillar_3_cross_lane_bus_and_lean_bridge"]["lean_437_cross_lane_import_bridge"]
        data = subprocess.check_output(["git", "show", f"{V438}:THOUGHT/LAB/{NEON}"], cwd=LAB)
        if sha256(data).hexdigest() != bridge["imported_neon_sha256"]:
            raise ValueError("v438 historical Eigen Buddy import mismatch")
        lean_replay.check(binary, data, imports=build, output=Path(NEON).stem)
        names += lean_replay.check(binary, files[BRIDGE], imports=build)
    return len(names)


def measurements(version, driver, receipt, entries):
    read_checked(local_path(LAB, HARNESS), entries[HARNESS])
    saved = sys.path[:]
    try:
        module = runpy.run_path(str(local_path(FRONTIER, driver)))
    finally:
        sys.path[:] = saved
    if Path(module["h2"].__file__).resolve() != LAB / HARNESS:
        raise ValueError("Unexpected harness import")
    results = [key for key in receipt if key.startswith("part") and "_lean_" not in key]
    if len(results) != len(CALLBACKS[version]):
        raise ValueError("Unexpected number of measurement blocks")
    selected = {}
    for index, callback in enumerate(CALLBACKS[version], 1):
        key, = [k for k in results if k.startswith(f"part{index}_")]
        selected[key] = module[callback]
    return compare_blocks(f"v{version}", {k: receipt[k] for k in results}, selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("versions", nargs="*", type=int, metavar="VERSION")
    parser.add_argument("--lean", action="store_true", help="compile the version-specific Lean sources")
    parser.add_argument("--companions", action="store_true",
                        help="with --lean, check the exact original rejections and separate v426-428 proofs")
    parser.add_argument("--measurements", action="store_true", help="compare v443-446 callbacks and verify Lean")
    parser.add_argument("--build-dir", type=Path, help="existing scratch directory for v438 imports")
    args = parser.parse_args()
    if args.companions and (not args.lean or args.measurements):
        parser.error("--companions requires --lean and is separate from --measurements")
    versions = args.versions or (list(CALLBACKS) if args.measurements else list(VERSIONS))
    if len(set(versions)) != len(versions):
        parser.error("Choose each version once")
    if any(v not in VERSIONS or (args.measurements and v not in CALLBACKS) for v in versions):
        parser.error("Supported versions are 426-446, measurements only 443-446")
    if args.lean and 438 in versions and args.build_dir is None:
        parser.error("v438 needs --build-dir pointing to a disk-backed scratch allocation")
    entries = pins()
    binary = lean_replay.compiler("4.37.1") if args.lean or args.measurements else None
    proofs = blocks = checked = 0
    failures = []
    outcomes = []
    for version in versions:
        try:
            driver, receipt, proof, files = suite(version, entries)
            if args.companions and version in catos_companions.COUNTS:
                reports, outcome = catos_companions.verify(version, files[proof], binary)
                outcomes.append(outcome)
            else:
                reports = verify_lean(version, receipt, proof, files, binary, args.build_dir) if binary else 0
            count = measurements(version, driver, receipt, entries) if args.measurements else 0
            if binary:
                suite(version, entries)
        except (ValueError, OSError, subprocess.CalledProcessError) as error:
            print(f"v{version} failed: {error}", file=sys.stderr, flush=True)
            failures.append(version)
            continue
        checked += 1
        blocks += count
        proofs += reports
    if failures:
        raise SystemExit(f"{checked}/{len(versions)} passed the requested checks. Failed: {failures}")
    if args.companions:
        for outcome in outcomes:
            print(outcome)
        print(f"Strict originals passed {checked - len(outcomes)}/{checked}, "
              f"separate companions passed {len(outcomes)}/{len(outcomes)}, "
              f"coverage {checked}/{len(versions)} ({proofs} published Lean reports)")
        return
    print(f"Verified {checked} CatOS file sets, {proofs} live Lean reports, {blocks} live measurement blocks")


if __name__ == "__main__":
    main()
