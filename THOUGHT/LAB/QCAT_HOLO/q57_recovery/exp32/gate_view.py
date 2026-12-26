"""Exact field projection from the richer frozen driver output to the strict Lab schema."""
import json

from .trial import GATE, HERE, PAIRS, digest, logs, read, report, require


def view():
    raw = read(PAIRS)
    require(report(*logs()) == raw, "ledger mismatch")
    fields = ("candidate", "baseline", "signal", "noise", "valid", "uncertainty")
    rows = {case:{key:source[key] for key in fields} for case, source in raw["rows"].items()}
    return dict(plan_sha256=raw["plan_sha256"], trials=raw["trials"], rows=rows)


def check_view():
    path = HERE/"gate_rows.json"
    record = read(GATE/"002.result.json")
    require(read(path) == view(), "score projection mismatch")
    require(digest(path.read_bytes()) == record["sha256"], "record hash mismatch")


if __name__ == "__main__":
    print(json.dumps(view(), indent=2, sort_keys=True, allow_nan=False))
