"""Experiment starter. Each target checks an existing result unless capture is explicit."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from _lib.experiments import starter
from _lib.verification import require_checks

OUTPUT = {"measurement": "measurements.json", "proof": "proof.json",
          "paired": "pairs.json", "blind": "scores.json",
          "figure": "readings.png", "cartridge": "readings.holo"}


def build(root, kind):
    if kind == "paired":
        from .paired import compare
        return compare(root)
    if kind == "blind":
        from .blind import evaluate
        return evaluate(root)
    if kind == "measurement":
        from .measurement import measure
        return measure(root)
    if kind == "proof":
        from .proof import prove
        return prove(root)
    if kind == "figure":
        from .figure import render
        return render(root)
    if kind == "cartridge":
        from .cartridge import cartridge
        return cartridge(root)
    raise ValueError(kind)


def run(root, kind, *, check=True):
    return starter.run(root, OUTPUT[kind], lambda base: build(base, kind), check=check)


def main(argv=None):
    require_checks()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("kind", choices=[*OUTPUT, "preview"])
    parser.add_argument("--capture", action="store_true", help="create one new output in your lane")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    if args.capture and (args.kind == "preview" or __package__ == "_tools.templates"):
        parser.error("Capture only in your own experiment module")
    if args.kind == "preview":
        for kind in OUTPUT:
            value = build(root, kind)
            data = (value.png() if kind == "figure" else
                    (json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii"))
            print("Synthetic preview", kind, len(data), "bytes", sha256(data).hexdigest())
        return
    path = run(root, args.kind, check=not args.capture)
    print("Captured" if args.capture else "Verified", path.name)


if __name__ == "__main__":
    main()
