"""Read-only D07 schedule and saved preflight audit. Never import a historical driver."""
import ast
from hashlib import sha256

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs
from _lib.verification.preflight import canonical_pin, check_inventory, digest, spatial_coverage
from _refactor import d07_headers

INDEX = "_tools/d07_replay_pins.json"
PIN = "627bf18cd01586c25b9163295897590119d28c8a2210de52e11ad2c435f71c54"
LANE = str(d07_headers.LANE.relative_to("THOUGHT/LAB"))
BASE = LANE + "/official/family10h_relation_spatial_pair_readout_v1"
SEGMENTED = BASE + "_1_segmented"
RECEIPT = LANE + "/runs/family10h_relation_spatial_pair_readout_v1_0/attempt_1/RELATION_SPATIAL_PHYSICAL_PREFLIGHT_RECEIPT.json"
TARGET = "/relation_spatial_target.py"
SCHEDULE = "/RELATION_SPATIAL_PUBLIC_SCHEDULE"
MANIFEST = "/RELATION_SPATIAL_IMPLEMENTATION_MANIFEST.json"
GRAMMAR = "/RELATION_GRAMMAR.json"
PROOF = "/RELATION_MARGINAL_EQUALITY_PROOF.json"


def registry():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


def packages(pins):
    dirs = sorted(p.removesuffix(TARGET) for p in pins if p.endswith(TARGET))
    if len(dirs) != 17 or not {BASE, SEGMENTED}.issubset(dirs):
        raise ValueError("Incomplete D07 package inventory")
    for folder in dirs:
        official = BASE if folder == BASE else SEGMENTED
        tsv = official.replace(LANE, "CAT_CAS/data/family10h_dumps") + SCHEDULE + ".tsv"
        yield folder, official, tsv


def links(files):
    pins = registry()
    for folder, official, tsv in packages(pins):
        relevant = [k for k in pins if k.startswith(folder + "/")]
        relevant.extend([official + PROOF, tsv, "_refactor/reviewed_d07.tsv"])
        if folder == BASE:
            relevant.append(RECEIPT)
        ok = files.get(INDEX) == PIN and all(files.get(k) == pins[k] for k in relevant)
        yield dict(path=folder + TARGET, target=tsv, line=1, sha256=pins[tsv],
                   proof=official + PROOF, receipt=RECEIPT if folder == BASE else None,
                   kind="pinned offline inputs" if ok else "input drift")


def checklist(raw):
    tree = ast.parse(raw)
    value, = [n.value for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == "TARGET_PREFLIGHT_CHECKS" for t in n.targets)]
    names = ast.literal_eval(value)
    if len(names) != 32 or len(set(names)) != 32:
        raise ValueError("Unexpected preflight checklist")
    return names


def package(raw, folder, official, tsv):
    grammar = decode(raw[folder + GRAMMAR])
    manifest = decode(raw[folder + MANIFEST])
    schedule = decode(raw[folder + SCHEDULE + ".json"])
    ids = (grammar, manifest, schedule)
    if any(o["transaction_run_id"] != official.split("/")[-1] + "_0"
           or o["science_package_id"] != official.split("/")[-1] for o in ids):
        raise ValueError("Wrong package or transaction")
    count, decision = {
        BASE: (4096, "FAMILY10H_SPATIAL_RELATION_READOUT_BUILD_READY_AWAITING_AUTHORIZATION"),
        SEGMENTED: (10240, "FAMILY10H_SEGMENTED_SPATIAL_RELATION_READOUT_BUILD_READY_AWAITING_AUTHORIZATION"),
    }[official]
    if (schedule["schema"] != "FAMILY10H_RELATION_SPATIAL_PUBLIC_SCHEDULE_MANIFEST_V3"
            or manifest["schema"] != "FAMILY10H_RELATION_SPATIAL_IMPLEMENTATION_MANIFEST_V1"
            or grammar["schema"] != "FAMILY10H_RELATION_SPATIAL_GRAMMAR_V1"
            or set(schedule["claim_boundary"]) != {"live_authority", "post_observation_scheduling_allowed",
                                                  "small_wall_crossed"}
            or any(v is not False for v in schedule["claim_boundary"].values())
            or manifest["claim_boundary"]["small_wall_crossed"] is not False
            or manifest["blockers"] != []
            or manifest["package_decision"] != decision
            or not manifest["schedule_tuple_count"] == schedule["tuple_count"] == count
            or not manifest["expected_pair_observation_count"] == schedule["expected_pair_observation_count"] == count*256
            or not manifest["pair_measurements_per_row"] == schedule["pair_sample_count_per_row"] == 256
            or schedule["expanded_schedule_file_sha256"] != sha256(raw[tsv]).hexdigest()
            or manifest["schedule_sha256"] != schedule["canonical_schedule_sha256"]
            or manifest["grammar_sha256"] != canonical_pin(grammar, "grammar_sha256")):
        raise ValueError(f"Unverified D07 package {folder}")
    canonical_pin(schedule, "schedule_manifest_sha256")
    canonical_pin(manifest, "manifest_sha256")
    return schedule


def review_receipt(raw, names):
    receipt = decode(raw[RECEIPT])
    identity = receipt["artifact_identity"]
    if (receipt["schema"] != "FAMILY10H_RELATION_SPATIAL_TARGET_PREFLIGHT_V2"
            or receipt["status"] != "TARGET_PREFLIGHT_PASSED" or receipt["preflight_backend"] != "physical_observed"
            or receipt["small_wall_crossed"] is not False or any(receipt[k] != 0 for k in
                ("target_contact_count", "live_invocation_count", "pmu_acquisition_count"))):
        raise ValueError("Historical preflight verdict changed")
    for kind, suffix in (("grammar", GRAMMAR), ("manifest", MANIFEST)):
        # Only this pinned historical receipt uses the CRLF rendering. The
        # checkout's LF bytes must first pass their own independent file pins.
        original = raw[BASE + suffix]
        if (b"\r" in original or sha256(original.replace(b"\n", b"\r\n")).hexdigest() != identity[kind + "_file_sha256"]
                or canonical_pin(decode(original), kind + "_sha256") != identity[kind + "_canonical_sha256"]):
            raise ValueError("Historical file or canonical digest mismatch")
    schedule = decode(raw[BASE + SCHEDULE + ".json"])
    for key, source in (("schedule_manifest_sha256", "schedule_manifest_sha256"),
                        ("schedule_canonical_sha256", "canonical_schedule_sha256"),
                        ("schedule_tsv_sha256", "expanded_schedule_file_sha256")):
        if identity[key] != schedule[source]:
            raise ValueError("Historical schedule mismatch")
    return check_inventory(receipt, names)


def verify():
    pins = registry()
    raw = inputs(lab_root(), pins)
    names = checklist(raw[BASE + TARGET])
    expected = {str(d07_headers.directory(k).relative_to("THOUGHT/LAB")) + "/generated_source"
                for k in d07_headers.registry()}
    coverage = {}
    for folder, official, tsv in packages(pins):
        if folder != official and folder not in expected:
            raise ValueError("Unknown D07 screen")
        if checklist(raw[folder + TARGET]) != names:
            raise ValueError("Variant checklist drift")
        schedule = package(raw, folder, official, tsv)
        if folder != official:
            for suffix in (GRAMMAR, SCHEDULE + ".json", MANIFEST):
                if decode(raw[folder + suffix]) != decode(raw[official + suffix]):
                    raise ValueError("Generated package differs from its segmented source")
            continue
        lines = spatial_coverage(raw[tsv], schedule["schedule_columns"], segmented=official == SEGMENTED)
        proof = decode(raw[official + PROOF])
        if (proof["passed"] is not True or not proof["checks"] or not all(v is True for v in proof["checks"].values())
                or proof["line_coverage_sha256"] != digest(lines)
                or {proof["line_coverage_count"]} != set(lines.values())):
            raise ValueError("Marginal coverage proof mismatch")
        coverage[official] = lines["0"]
    count = review_receipt(raw, names)
    if registry() != pins or inputs(lab_root(), pins) != raw:
        raise ValueError("D07 inputs changed")
    return coverage, count


if __name__ == "__main__":
    totals, checks = verify()
    print(f"17 packages, per-line coverage {totals[BASE]} and {totals[SEGMENTED]}, "
          f"{checks} saved preflight checks. No live authorization.")
