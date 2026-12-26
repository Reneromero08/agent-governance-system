"""Check two existing receipts against their pinned mechanisms. No experiment drivers."""
from _lib.env_paths import lab_root
from _lib.experiments import inputs, check_result, decode
from _lib.verification.formalgen import issue, kernel

ROOT = "CAT_CAS/active/birth_of_a_compass/automorphic_instruments/pilot_precision253/"
PINS = {
    "picard_pilot_local253.mechanism.json": "938c6845fcb7e630b9cf4d77c121cf54fec7dcd09c534fcce96d5f86e4ea0a5c",
    "picard_pilot_offset253.mechanism.json": "0c177b36b6aaeae6450315b4c88abf5e66cf12a94e21c587a230793719877ca1",
    "evidence_local253.json": "31a6fedcef0af90c0a89af6e52fff9138c2d07415841b0bf7f53603db9a82f48",
    "evidence_offset253.json": "139213d159699bdb1c92eca8123daf289e399babb76f3f7d35c900e9158a1eb6",
}


def verify():
    root = lab_root()
    pins = {ROOT + name: digest for name, digest in PINS.items()}
    raw = inputs(root, pins)
    kernel("set_option autoImplicit false\ntheorem replayIdentity (n : Nat) : n = n := rfl\n")
    previous = None
    count = 0
    for label in ("local253", "offset253"):
        name = ROOT + f"picard_pilot_{label}.mechanism.json"
        expected = decode(raw[ROOT + f"evidence_{label}.json"])
        cert = expected["formalgen_certification"]
        values = {r["test_id"]: (r["actual"], r["predicted"]) for r in cert["numerical_results"]}
        payload = {k: v for k, v in expected.items() if k not in ("receipt", "formalgen_certification")}
        actual = issue(root / name, file_sha=pins[name], mechanism_sha=cert["record_sha256"],
                       values=values, evidence=payload, previous=previous)
        check_result(label, expected, actual)
        previous = actual["receipt"]["receipt_hash"]
        count += len(values)
    if inputs(root, pins) != raw:
        raise ValueError("FormalGen replay inputs changed")
    return count


if __name__ == "__main__":
    print(f"Two chained receipts reproduced from {verify()} saved values. Measurements not rerun.")
