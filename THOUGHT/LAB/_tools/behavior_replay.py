"""Check a recorded Compass reversal on saved visible responses. No driver or model load."""
from _lib.experiments import check_result, decode
from _lib.numerics.behavior import capture, intervention
from _tools.lab_drift import blobs

BASE = "CAT_CAS/active/birth_of_a_compass/knowability_reports/"
RECORD = BASE + "recast_records.json"
SLABS = BASE + "phase_slabs.json"
WITNESS = BASE + "phase_witness.py"
PINS = {
    RECORD: "2a19e754a6e421ceaf482ca1ab2edc2d96ade036000b6707591da828d84554ee",
    SLABS: "f10500b2a880b3fbf8e3a98f5566bf33640aed5427c817b4c70784ce01b7639d",
    WITNESS: "8e1d073cfdc541fb9bbfaa084498a6c4e7702252bf024e4f5b18ea4b6dd6f649",
}


def _case(data, section):
    case, = [row for group in data["panels"].values() for row in group[section] if row["seed"] == 279102]
    return case


def check(record, report):
    case = _case(record, "cases")
    detail = _case(report, "details")
    inputs = case["visible"]["rows"]
    if len(inputs) != 31 or case["k"] != 217 or detail["k"] != 217:
        raise ValueError("Unexpected visible panel")
    issued = case["issued"]
    jobs = (("learn", 52), ("cold", 62), ("learn", 42), ("shuffle", 62))
    masks = [issued["outcomes"][name]["paid"][i] for name, i in jobs]
    values = [int(mask, 16) for mask in masks]
    good_a, good_b, bad_a, bad_b = values
    if (any(v < 0 or v.bit_length() > 217 or hex(v) != mask for v, mask in zip(values, masks))
            or good_a - bad_a != 1 << 146 or bad_b - good_b != 1 << 146
            or good_a ^ bad_a != 1 << 146 or bad_b ^ good_b != 1 << 146):
        raise ValueError("Intervention is not the same one-bit restoration")
    failures = [issued["responses"][mask] for mask in masks]
    check_result("recorded failed rows", [0, 0, 1 << 19, 1 << 26], failures)
    check_result("obstruction certificate", dict(
        masks=masks, failed=failures, sizes=[x.bit_count() for x in values],
        ids=[list(issued["responses"]).index(mask) for mask in masks]), detail["certificate"])

    def panel(mask):
        return capture((str(i), probe, bool(mask & (1 << i))) for i, probe in enumerate(inputs))

    reference = panel(0)
    a1, b0, a0, b1 = map(panel, failures)
    return dict(A=intervention(reference, a0, a1), B=intervention(reference, b0, b1))


def links(head, files):
    if any(files.get(p) != h for p, h in PINS.items()):
        raise ValueError("Behavior evidence unavailable or changed")
    issues = []
    data = dict(blobs(head, PINS, issues, PINS))
    if issues or data.keys() != PINS.keys():
        raise ValueError("Behavior evidence bytes differ")
    effects = check(decode(data[RECORD]), decode(data[SLABS]))
    for target in (RECORD, SLABS):
        yield dict(path=WITNESS, line=1, target=target, name="Compass 279102", pins=PINS,
                   reuse="_lib/numerics/behavior.py", effects=effects, kind="saved visible responses")
