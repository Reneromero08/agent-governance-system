"""Route repeated historical functions to reviewed, opt-in replacements for new drivers."""
from collections import Counter

from _tools.lab_drift import sources
from _tools.lab_inventory import functions

COMPASS = "CAT_CAS/active/birth_of_a_compass/"
FORMAL = "_lib/verification/formalgen.py"
LEAN_NAMES = "_lib/verification/lean_names.py"
MEASURE = "_lib/experiments/measurements.py"
ACCOUNT = "_lib/experiments/accounting.py"
HAAR = "_lib/numerics/haar.py"
ADAPTER = "_lib/numerics/adapters.py"
BRIDGE = COMPASS + "neon_compass_aids/knowability_bridge/"
GUEST = "_lib/runtime/guest.py"
D07 = "CAT_CAS/dormant_gold/d07_pmu_carrier_tomography/official/family10h_relation_spatial_pair_readout_v1"
REVIEW = "_lib/verification/preflight.py"
HASH = "_lib/evidence/files.py"
CAT_INPUT = "_lib/runtime/cat_cas.py"

# Frozen examples define the syntax on the current interpreter. Names alone are insufficient.
EXAMPLES = {
    "EIGEN_HOLO/holo/container/proof_v5.py": (
        "4c437b5fe2e35c2479f0d866358c20ae4dc45efe74ee6fa1d7ff98d2a2348e42",
        {"_declared_lean_theorems": (LEAN_NAMES, "declared_theorems (stripped Lean, navigation only)")}),
    "EIGEN_HOLO/eigen_buddy/cybernetic_truth/_inference_full.py": (
        "bf28cb79e82fbda09a7a3b23bb7f6c1374c269a6f4edbf76a8153719b6ba836a",
        {"make_hook": (ADAPTER, "residual_adapters (layer output, preserves singleton tuples)")}),
    COMPASS + "knowability_reports/rebid_run.py": (
        "3e4c2b84be558d910b9211fa341f06856508d066944a02c45ba1e7f1b54a6a77",
        {"usage": (ACCOUNT, "usage (Linux, monotonic start)"),
         "record": (ACCOUNT, "receipt (score/replay, full JSON filename)")}),
    COMPASS + "knowability_reports/backcast_run.py": (
        "eb520e254022257fbee43f835c0c0ea29d14bad1d37bf12a86b297f96ed709ac",
        {"record": (ACCOUNT, "receipt (score/replay, full JSON filename)")}),
    COMPASS + "knowability_engine/common_record/archive.py": (
        "d723071f62112833de65b3bf32dfb1a9f680c2736677b173fc5a9ca1966004ef",
        {"save": (ACCOUNT, "receipt (record/check, full JSON filename)")}),
    "QCAT_HOLO/wave4/qcat_v4_haar_qcspace_harmonics_suite.py": (
        "2ea1ac8f57793cd428424625ae2876e52dbeb7eb2917972bf67f12b7aff67325",
        {"haar_isometry": (HAAR, "wave4_isometry")}),
    "QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge_suite.py": (
        "b70657697af5e1bfaabd1a0054499f2117651ef409817cb381eea3452c34b863",
        {"haar_isometry": (HAAR, "haar_isometry"), "haar_unitary": (HAAR, "haar_unitary")}),
    "QCAT_HOLO/wave9_entropy_cone/qcat_v9_holographic_entropy_cone_suite.py": (
        "0cd3f6d70f85fc3fbbcaceece91f6b18a8ab6b46e06b23b67e2df5a49b912e3f",
        {"haar_unitary": (HAAR, "wave9_unitary")}),
    COMPASS + "automorphic_instruments/picard_clock/occupy.py": (
        "67116f75e01680a7d71650e3b4b148eec02f14c607b107ea8aa3b0dc39676e70",
        {"record": (MEASURE, "record (picard, include .json)")}),
    COMPASS + "self_expanding_compass/beyond_calibration/bank_memory.py": (
        "4960ec826cbe156db7189c507a3fb04610d893b5f5cb9eea768f87a175471ecf",
        {"save": (MEASURE, "record (bank JSON or raw bytes)")}),
    COMPASS + "studies/phase/active_cadence/cadence_source.py": (
        "a740be12580177eb31963e3df52fa2e4501fee199ca71478c60a6f69630f807f",
        {"seal": (MEASURE, "record (cadence JSON or raw bytes)")}),
    "CAT_CAS/active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E39_qpe.py": (
        "b76002f020c98d72d6af2936791f91500c684801c57095e7d8646ad69d8118f9",
        {"_cat_cas_paths": (CAT_INPUT, "resolve_input (readers only)")}),
    "CAT_CAS/archive/a03_retired_frontiers/phase_qemu_v14/apply_to_qemu.py": (
        "df93a06375a877ff1c459db3c1028a8eb54382e2418414c366305f0793f484dc",
        {"sha256_file": (HASH, "sha256_file")}),
    "CAT_CAS/active/small_wall_phase6/phase6b6/qualification/portable_target_qualification.py": (
        "d40470e5d85c91cd6fd92100c170b4db17c3d8909d49f16512096b9e8663d4b6",
        {"file_sha256": (HASH, "sha256_file")}),
    "CAT_CAS/dormant_gold/d02_audio_phase_lane/waveform_refs/audio_phase_native_computer_v1/adjudicator.py": (
        "ce1b618cc50389ff9b3dd1eebe4d1d367e7532b636ebe8e3c6f767a744d3a92e",
        {"sha256_file": (HASH, "sha256_file")}),
    "CAT_CAS/active/small_wall_phase6/gate_r/gate_r_review.py": (
        "863f380f54255d83ea3c18f4e22fb096b2f626ffe3867f2c5378a2151abeda0f",
        {"sha256_file": (HASH, "sha256_file")}),
    D07 + "/relation_spatial_target.py": (
        "3c0afd32f8ac621bc42ae9bb397afe690874a55df672cc62c313465468646aeb",
        {"target_preflight": (REVIEW, "check_inventory (saved verdict only)")}),
    D07 + "_1_segmented/relation_spatial_public.py": (
        "d868540e474cd368e45a4d21799058b35d2967a5da5b3279f9ef91da826765ee",
        {"validate_schedule": (REVIEW, "spatial_coverage (offline TSV)")}),
    BRIDGE + "compass_qemu_recursive_score27.py": (
        "ee3412a163fd6a40779576251a04a017022cd6f8181609c51097423357d9d400",
        {"_expected_tape_sha": (GUEST, "expected_tape_sha"), "_scratch_parent": (GUEST, "scratch_parent")}),
    BRIDGE + "compass_qemu_wave32_vm.py": (
        "bd968231fc927f7b452c2dbd8adacd9a6b1c6bde2bca6c8bc53861033880a208",
        {"_scratch_parent": (GUEST, "scratch_parent")}),
    COMPASS + "studies/inquiry/active_inquiry/verify.py": (
        "424d786f9065259dc31639c54b02b125e4992211011938c74bea75810d9ee25f",
        {"kernel": (FORMAL, "kernel"), "main": (FORMAL, "verify_pair"),
         "checks": (FORMAL, "exact_checks (select declared metrics explicitly)")}),
    COMPASS + "studies/geometry/blind_geometry/verify.py": (
        "c81489a55cff4cafaed73e439904475a7bdbab66f28974dcb9f7b9f9ac3955b4",
        {"main": (FORMAL, "verify_pair")}),
    COMPASS + "automorphic_instruments/one_digit/verify253.py": (
        "f492344dcbdc4fc529b5a599228d6790fbffd6d3a6a8527f5c431c178c096046",
        {"issue": (FORMAL, "issue")}),
}


def signatures(head, files, *, examples=None):
    examples = EXAMPLES if examples is None else examples
    routes = {}
    issues = []
    pins = {p: row[0] for p, row in examples.items()}
    if any(files.get(p) != sha for p, sha in pins.items()):
        raise ValueError("Adapter example changed. Review the mapping before use")
    for p, tree in sources(head, pins, issues, pins):
        wanted = examples[p][1]
        found = Counter()
        for row in functions(p, tree, pins, numeric=False):
            if row["name"] in wanted:
                found[row["name"]] += 1
                key = row["signature"]
                if key in routes:
                    raise ValueError("Duplicate adapter route")
                routes[key] = (*wanted[row["name"]], p)
        if found != Counter(wanted.keys()):
            raise ValueError(f"Ambiguous or missing example in {p}")
    if issues:
        raise ValueError(f"Unverified adapter examples {issues}")
    return routes


def links(trees, files, routes):
    for path, tree in trees:
        for row in functions(path, tree, files, numeric=False):
            yield from suggestions(row, files, routes)


def suggestions(row, files, routes):
    if row["signature"] in routes:
        target, helper, example = routes[row["signature"]]
        if row["path"] != target:
            yield dict(row, target=target, reuse=helper, example=example,
                       kind="review for new callers" if target in files else "library absent from index")


def for_driver(name):
    """Check one committed example for the starter, even with the graph service offline."""
    from _lib.evidence.files import sha256_file
    from _refactor.local_paths import local_path
    from _tools.lab_drift import LAB, git, lab_name
    from _tools import compass_profiles

    path = lab_name(str(name))
    if not path.endswith(".py"):
        raise ValueError("Expected a Lab Python driver")
    head = git("rev-parse", "HEAD").decode().strip()
    files = {p: spec[0] for p, spec in EXAMPLES.items()}
    files.update({p: spec[0] for p, spec in compass_profiles.EXAMPLES.items()})
    routes = compass_profiles.merged(head, files, signatures(head, files))
    files[path] = sha256_file(local_path(LAB, path))
    for target, _, _ in routes.values():
        if target not in files:
            files[target] = sha256_file(local_path(LAB, target))
    issues = []
    rows = list(links(sources(head, [path], issues, files), files, routes))
    if issues:
        raise ValueError("Use an unchanged committed Python driver for --like")
    return sorted({(row["target"], row["reuse"]) for row in rows})
