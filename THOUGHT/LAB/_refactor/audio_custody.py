"""Read-only D02 record verification. No study imports and no adjudication."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

from .firmware_archive import BACKUP
from . import audio_history

LAB = Path(__file__).resolve().parents[1]
PACKAGE = LAB / "CAT_CAS/dormant_gold/d02_audio_phase_lane/waveform_refs/audio_phase_native_computer_v1"
SNAPSHOT = "290f89a0dc713f98b9574cbc1738a20c5880d23d"
OLD = ("THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/"
       "14_noncollapse_frontier/phase6b6/live_small_wall/audio_frequency_wave_substrate/"
       "audio_phase_native_computer_v1/")
PINS = {
    "PROSPECTIVE_CONTRACT.json": "c1d35b01187fd14353532740a375077aab2621b813e46b30d9f4c5a644b1103a",
    "PROSPECTIVE_RAW_SEAL.json": "c7f0c437683000bccff8f2d2daa9c82b91b15eaaa69b2e051d84caab6d75cd2d",
    "PROSPECTIVE_RAW_RESULTS.json": "7baed9c8af6a30cbdd5148e55cc253fef1687a7599e7ce7aa43180f75c116d45",
    "FINAL_RESULTS.json": "9eb3add87ef5398b98ee771d296cb66b920734db8463750bff35a4480452fb44",
    "INDEPENDENT_VERIFICATION.json": "69341f4195c15325c3470945f68ed349d51fb5d292ac855af4a6464a2eef7901",
}


def digest(value):
    return sha256((json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()).hexdigest()


def check_records(files):
    for name, expected in PINS.items():
        if sha256(files[name]).hexdigest() != expected:
            raise ValueError(f"Changed record {name}")
    contract = json.loads(files["PROSPECTIVE_CONTRACT.json"])
    seal = json.loads(files["PROSPECTIVE_RAW_SEAL.json"])
    raw = json.loads(files["PROSPECTIVE_RAW_RESULTS.json"])
    final = json.loads(files["FINAL_RESULTS.json"])
    report = json.loads(files["INDEPENDENT_VERIFICATION.json"])
    for obj, key in [(contract, "contract_sha256"), (report, "document_sha256")]:
        if obj[key] != digest({k: v for k, v in obj.items() if k != key}):
            raise ValueError(key)
    identities = [{k: r[k] for k in ("input", "input_identity", "program", "program_identity")}
                  for r in raw["records"]]
    if digest(identities) != contract["input_set_sha256"]:
        raise ValueError("Input order mismatch")
    if not (len(identities) == raw["case_count"] == contract["case_count"] == seal["case_count"]
            == report["reexecution"]["case_count"] == 472
            and seal["raw_bytes"] == len(files["PROSPECTIVE_RAW_RESULTS.json"])
            and seal["raw_sha256"] == PINS["PROSPECTIVE_RAW_RESULTS.json"]
            and raw["contract_sha256"] == contract["contract_sha256"] == seal["contract_sha256"]
            and len({r["engine_fingerprint"] for r in (raw, contract, seal, final, report)}) == 1):
        raise ValueError("Inconsistent D02 evidence")
    return report["scope"]["start_commit"], report["order_proof"]["pre_adjudication_commit"]


def verify(archive_root=None, history_objects=None):
    files = {name: (PACKAGE / name).read_bytes() for name in PINS}
    ids = check_records(files)
    if archive_root:
        with ZipFile(archive_root / BACKUP) as archive:
            for name, data in files.items():
                if archive.namelist().count(OLD + name) != 1 or archive.read(OLD + name) != data:
                    raise ValueError(f"Backup mismatch {name}")
    git = ["git", "--no-replace-objects", "cat-file"]
    for name, data in files.items():
        if subprocess.check_output([*git, "blob", SNAPSHOT + ":" + OLD + name], cwd=LAB) != data:
            raise ValueError(f"Snapshot mismatch {name}")
    objects = subprocess.check_output([*git, "--batch-check"], cwd=LAB, text=True,
                                      input="".join(key + "\n" for key in ids)).splitlines()
    result = {"records": len(files), "ordered_inputs": 472, "backup_checked": bool(archive_root),
              "cited_objects": objects, "original_order_and_scope": "not independently verified"}
    if archive_root:
        audio_history.check_bundle(archive_root)
        result["bundle_checksums_verified"] = True
    if history_objects is not None:
        result["history"] = audio_history.verify(history_objects, PACKAGE, OLD, ids)
        result["original_order_and_scope"] = "verified from recovered Git objects"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--history-objects", type=Path, help="Standalone unpacked audio Git object directory")
    args = parser.parse_args()
    print(json.dumps(verify(args.archive_root, args.history_objects), indent=2))
