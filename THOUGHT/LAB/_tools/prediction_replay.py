"""Compare the small prediction index against all 32 sealed Compass records, one at a time."""
from hashlib import file_digest

from _lib.env_paths import lab_root
from _lib.experiments import checked_bytes
from _refactor import evidence_links as links
from _refactor.local_paths import local_path


def projection(data):
    body = links.coordinates(data)
    if not isinstance(body, dict) or set(body) != {"archive", "inputs", "school", "source"}:
        raise ValueError("Unrecognized Compass prediction")
    return {key: body[key] for key in ("inputs", "school", "source")}


def verify():
    root = lab_root()
    catalog = links.prediction_catalog(root.parents[1])
    if set(catalog["files"]) != {p.name for p in links.PREDICTIONS}:
        raise ValueError("Incomplete prediction coverage")
    targets = set()
    fields = large = total = 0
    for path, school in links.PREDICTIONS.items():
        data = checked_bytes(local_path(root, path.relative_to(links.LAB)), catalog["files"][path.name])
        subset = projection(data)
        if subset != catalog["inputs"][school]:
            raise ValueError(f"Input fields changed in {path}")
        if len(data) > links.MAX_BYTES:
            large += 1
            total += len(data)
        del data
        for _, digest in links.prediction_fields(subset):
            fields += 1
            targets.add(digest)
    if targets != catalog["targets"].keys():
        raise ValueError("Missing or unrelated prediction targets")
    for digest, name in catalog["targets"].items():
        with local_path(root, name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Prediction input changed: {name}")
    return len(catalog["files"]), fields, len(targets), large, total


if __name__ == "__main__":
    print("Sealed records, fields, distinct inputs, oversized records and bytes", verify())
