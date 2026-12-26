"""Pure checks for frozen experiment packages. No machine probes or live authority."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return sha256(data.encode("ascii")).hexdigest()


def canonical_pin(record, field):
    """Check an embedded self-digest, independently of the input file byte pin."""
    expected = digest({k: v for k, v in record.items() if k != field})
    if record.get(field) != expected:
        raise ValueError(f"Incorrect {field}")
    return expected


def check_inventory(report, required):
    """Validate a saved positive verdict against an independent, complete check list."""
    names = tuple(required)
    checks = report["checks"]
    if not names or len(set(names)) != len(names) or set(names) != checks.keys():
        raise ValueError("Incomplete, duplicate or unexpected preflight checks")
    for name in names:
        row = checks[name]
        if not isinstance(name, str) or not name or row["name"] != name or row["passed"] is not True:
            raise ValueError(f"Unverified preflight check {name}")
    if report["failures"] != [] or report["passed"] is not True:
        raise ValueError("Preflight did not pass")
    return len(names)


def schedule_blocks(data, columns, *, count, width, fixed):
    """Validate exact tabular schema, execution order, fixed factors and block positions."""
    if type(count) is not int or type(width) is not int or min(count, width) <= 0 or count % width:
        raise ValueError("Invalid schedule dimensions")
    reader = csv.DictReader(StringIO(data.decode("utf8"), newline=""), delimiter="\t", strict=True)
    if reader.fieldnames != list(columns) or len(columns) != len(set(columns)):
        raise ValueError("Unexpected schedule columns")
    groups = defaultdict(list)
    seen = set()
    for index, row in enumerate(reader):
        if (index >= count or None in row or None in row.values() or not row["tuple_id"]
                or row["tuple_id"] in seen or row["execution_ordinal"] != str(index)):
            raise ValueError(f"Invalid tuple or ordinal at {index}")
        for key, expected in fixed.items():
            if row[key] != expected:
                raise ValueError(f"Changed {key} at {index}")
        seen.add(row["tuple_id"])
        block = groups[row["block_id"]]
        if not row["block_id"] or row["block_local_position"] != str(len(block)):
            raise ValueError(f"Invalid block position at {index}")
        block.append(row)
    if len(seen) != count or len(groups) != count // width or any(len(b) != width for b in groups.values()):
        raise ValueError("Incomplete schedule")
    return groups


def spatial_coverage(data, columns, *, segmented):
    """Apply the two D07 designs separately and recompute equal coverage from row ordinals."""
    if type(segmented) is not bool:
        raise ValueError("Select a reviewed schedule design")
    count, width = (10240, 4) if segmented else (4096, 8)
    blocks = schedule_blocks(data, columns, count=count, width=width, fixed={
        "q": "0", "source_lifetime": "alive_during_query", "post_observation_scheduling": "False",
        "source_cpu_expected": "4", "receiver_cpu_expected": "5"})
    cells = {(a, b) for a in ("relation_r0", "relation_r1") for b in ("relation_r0", "relation_r1")}
    controls = {"relation_sham", "scrambled_pair_control", "route_pressure_control", "distance_matched_control"}
    primary = "query_relation_pair"
    queries = Counter()
    first = []
    for block in blocks.values():
        matrix = [r for r in block if r["row_role"] == "relation_matrix"]
        if len(matrix) != 4 or {(r["r_prepare"], r["r_query"]) for r in matrix} != cells:
            raise ValueError("Incomplete relation matrix")
        if segmented:
            if len({r["query"] for r in block}) != 1:
                raise ValueError("Mixed query segment")
            if block[0]["query"] == primary:
                first.append(block[0])
        else:
            if {r["query"] for r in block if r["row_role"] == "relation_control"} != controls:
                raise ValueError("Incomplete controls")
            first.append(block[0])
        queries.update(r["query"] for r in block)
    expected = {key: 2048 if segmented else 512 for key in controls}
    if queries != dict(expected, query_relation_pair=2048):
        raise ValueError("Unbalanced queries")
    for key in ("session", "mapping", "source_order", "query_order", "cyclic_origin"):
        counts = Counter(r[key] for r in first)
        if len(counts) != (4 if key == "cyclic_origin" else 2) or len(set(counts.values())) != 1:
            raise ValueError(f"Unbalanced {key}")
    # Each ordinal covers the 256 positions sharing its residue modulo 16.
    residues = Counter(int(row["execution_ordinal"]) % 16 for block in blocks.values() for row in block)
    if len(residues) != 16 or set(residues.values()) != {count // 16}:
        raise ValueError("Unbalanced pair coverage")
    return {str(i): residues[i % 16] for i in range(4096)}
