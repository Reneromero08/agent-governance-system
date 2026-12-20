"""Classify missing QGT Markdown links against a reviewed upstream snapshot."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "_lib/qgt_lib"
REVIEW = Path(__file__).with_name("qgt_links.json")


def classify(root=ROOT, review=REVIEW):
    records = json.loads(review.read_text())
    for name, record in records["sources"].items():
        source = root / name
        if not source.resolve().is_relative_to(root.resolve()):
            raise ValueError(name)
        data = source.read_bytes()
        oid = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        lines = data.decode().splitlines()
        for number, old in record["links"]:
            target = source.parent / old
            if not target.resolve().is_relative_to(root.resolve()):
                raise ValueError(old)
            if (oid != record["blob"] or not 1 <= number <= len(lines)
                    or f"]({old})" not in lines[number - 1]):
                status = "review"
            elif target.exists():
                status = "present"
            else:
                status = "upstream-missing"
            yield name, number, old, status


if __name__ == "__main__":
    for path, line, link, status in classify():
        print(f"{path}:{line} {status} {link}")
