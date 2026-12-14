"""Pinned D07 header ancestry. See test_d07_headers for the offline reconstruction."""
import csv
import hashlib
import json
from pathlib import Path
import re

LANE = Path("THOUGHT/LAB/CAT_CAS/dormant_gold/d07_pmu_carrier_tomography")
BASE = LANE / "official/family10h_relation_spatial_pair_readout_v1_1_segmented"
MANIFEST = "RELATION_SPATIAL_SOURCE_HASHES.json"
HEADER = "relation_spatial_runtime.h"
RECEIPT = "SOURCE_PACKAGE_RECEIPT.json"
POINTER = f"/files/{HEADER}/sha256"
# The non-segmented package has identical header bytes, but a different source bundle.
BASE_SHA = "71160778cbadd9f85269614ea8bc6b30f666e78baee33ccb7ab8a7cb473cce62"
REGISTRY = Path(__file__).with_name("reviewed_d07.tsv")


def registry():
    with REGISTRY.open(encoding="ascii", newline="") as stream:
        rows = {}
        table = csv.DictReader(stream, delimiter="\t")
        if table.fieldnames != ["screen", "parent", "runner_sha256", "header_sha256", "receipt_sha256"]:
            raise ValueError("Invalid D07 review columns")
        for row in table:
            key = row["screen"]
            if not re.fullmatch("[a-z0-9_]+", key) or key in rows:
                raise ValueError("Invalid D07 screen")
            if not row.get("parent") or any(
                not re.fullmatch("[a-f0-9]{64}|-", row.get(field) or "") for field in table.fieldnames[2:]
            ):
                raise ValueError("Invalid D07 review pins")
            rows[key] = row
        return rows


def directory(key):
    return LANE / "screens" / f"family10h_relation_{key}_v1"


def runner(key):
    return directory(key) / f"run_relation_{key}.py"


def chain(rows, key):
    """Base runner first. Unknown delegates invalidate the entire review."""
    names = []
    while key != "-":
        if key in names or key not in rows:
            raise ValueError("Invalid D07 runner chain")
        names.append(key)
        key = rows[key]["parent"]
    return names[::-1]


def stamp(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}


def review(rows, src, sha, read):
    key = src.parents[1].name.removeprefix("family10h_relation_").removesuffix("_v1")
    if key not in rows or src != directory(key) / "generated_source" / MANIFEST:
        return None
    pins = rows[key]
    if pins["receipt_sha256"] == "-" and key != "query_odd_lifecycle_probe":
        return None
    original = read(BASE / MANIFEST, BASE_SHA)
    copied = read(src)
    header = read(BASE / HEADER, sha)
    variant = src.with_name(HEADER)
    generated = read(variant, pins["header_sha256"])
    if None in (original, copied, header, generated):
        return None
    if copied.replace(b"\r\n", b"\n") != original.replace(b"\r\n", b"\n"):
        return None
    if json.loads(original)["files"][HEADER] != stamp(header) or generated == header:
        return None
    names = chain(rows, key)
    if any(read(runner(n), rows[n]["runner_sha256"]) is None for n in names):
        return None

    result = dict(dst=str(BASE / HEADER), variant=str(variant), variant_sha256=pins["header_sha256"],
                  runners=[str(runner(n)) for n in names], status="reconstructed header")
    if pins["receipt_sha256"] != "-":
        path = directory(key) / RECEIPT
        data = read(path, pins["receipt_sha256"])
        if data is None:
            return None
        files = json.loads(data)["files"]
        # The receipt recorded the original CRLF manifest and the patched LF header.
        if files.get("source/" + MANIFEST) != stamp(original) or files.get("source/" + HEADER) != stamp(generated):
            return None
        result.update(receipt=str(path), status="receipt and reconstruction")
    return result
