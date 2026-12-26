"""Verify original driver and output bytes without executing measurements."""
from collections import Counter

from _lib.env_paths import lab_root
from _lib.experiments import decode, inputs, checked_bytes
from _lib.experiments.measurements import verify
from _refactor.local_paths import local_path

INDEX = "_tools/measurement_sources.json"
PIN = "d5dcf1a00586627f8f16bafc88ccbaabae7d202588dbd50d252ac3b02ca1c800"


def registry():
    return decode(inputs(lab_root(), {INDEX: PIN})[INDEX])


def links(indexed):
    if indexed.get(INDEX) != PIN:
        raise ValueError("Unindexed measurement registry")
    for driver, row in registry().items():
        valid = indexed.get(driver) == row["sha256"]
        for path, pin in row["outputs"].items():
            matched = valid and indexed.get(path) == pin
            yield dict(path=driver, line=0, target=path, style=row["style"],
                       kind="pinned measurement" if matched else "measurement drift")


def replay():
    root = lab_root()
    drivers, results = Counter(), Counter()
    rows = registry()
    for driver, row in rows.items():
        checked_bytes(local_path(root, driver), row["sha256"])
        style = row["style"]
        drivers[style] += 1
        for name, pin in row["outputs"].items():
            data = checked_bytes(local_path(root, name), pin)
            if verify(data, decode(data), style=style) != pin:
                raise ValueError(f"Round trip drift in {name}")
            results[style] += 1
    return dict(drivers), dict(results)


if __name__ == "__main__":
    print("Measurement format replay only | drivers and outputs", *replay())
