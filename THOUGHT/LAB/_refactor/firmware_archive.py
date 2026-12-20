"""Check the five D14 citations in place. Never extract or run archive members."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

DOCS = Path(__file__).resolve().parents[1] / "CAT_CAS/dormant_gold/d14_k10_voltage_tape/undervolt_research"
BACKUP = "01_FULL_REPO_BACKUPS/agent-governance-system_full_2026-12-04.zip"
BASE = "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_2_firmware/cpu_hack/"
BIOS = "bios_dump.bin"
LOG = "local_logs/catcas_vrm_probe.log"
PINS = {
    BIOS: (4194304, "b7c0c725c4b6f50f399a208e5cad6938baacdd8fa1bbc795098ca393083fbc91"),
    LOG: (47871, "0e9e7cacadf2dad96e6d76762946eab89f7c37f3d0da6649a7f10456b8324bfa"),
}


def citations():
    inventory = (DOCS / "UNDERVOLT_EVIDENCE_INVENTORY.md").read_text()
    if PINS[BIOS][1] not in inventory.lower():
        raise ValueError("BIOS source pin changed")
    for name, lines in (("UNDERVOLT_EVIDENCE_INVENTORY.md", {9: LOG, 21: BIOS, 33: LOG, 128: BIOS}),
                        ("UNDERVOLT_PATHWAY_1_BIOS_AGESA.md", {13: BIOS})):
        text = (DOCS / name).read_text().splitlines()
        for number, member in lines.items():
            if f"](50_2_firmware/cpu_hack/{Path(member).name})" not in text[number - 1]:
                raise ValueError(f"Review {name} line {number}")
            yield name, number, member


def verify(archive, member):
    size, digest = PINS[member]
    hits = [i for i in archive.infolist() if i.filename == BASE + member]
    if len(hits) != 1 or hits[0].file_size != size:
        raise ValueError(f"Missing, duplicate or wrong size: {member}")
    data = archive.read(hits[0])
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch: {member}")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive_root / BACKUP) as archive:
        for member in PINS:
            print(verify(archive, member), BASE + member)
        for row in citations():
            print(*row)
