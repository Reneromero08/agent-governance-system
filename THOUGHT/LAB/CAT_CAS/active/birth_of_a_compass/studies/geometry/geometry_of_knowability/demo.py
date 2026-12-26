"""Compare two measurement plans at the confidence level you require.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B demo.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: show how the same average can hide different confidence profiles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: read-only replay of the four-port model, without training
"""
import argparse
from fractions import Fraction
import json

from atlas import HERE, LEVELS, combine, cover, enumerate_all, extremal


def confidence(text):
    try:
        value = Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise argparse.ArgumentTypeError("use a fraction or decimal, e.g. 3/4 or 0.75") from None
    if not Fraction(1, 2) <= value <= 1:
        raise argparse.ArgumentTypeError("confidence must be between 1/2 and 1")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threshold", type=confidence, help="try 2/3, 0.75 or 1")
    args = parser.parse_args()

    atlas = enumerate_all()
    a, b = (combine(atlas, ticket) for ticket in extremal())
    saved = json.loads((HERE / "results.json").read_bytes())["geometry"]["extremal"]
    for name, plan in (("A", a), ("B", b)):
        if plan.export() != saved[name]:
            raise SystemExit(f"Plan {name} differs from results.json")

    print("Both plans match results.json")
    print("Minimum     Plan A     Plan B     More coverage")
    for level in LEVELS if args.threshold is None else (args.threshold,):
        left, right = cover(a.hist, level), cover(b.hist, level)
        winner = "tie" if left == right else ("A" if left > right else "B")
        print(f"{level!s:<8} {float(left):9.2%}  {float(right):9.2%}     {winner}")


if __name__ == "__main__":
    main()
