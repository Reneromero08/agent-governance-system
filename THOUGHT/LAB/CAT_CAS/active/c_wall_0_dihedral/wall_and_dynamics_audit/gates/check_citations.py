"""Citation gate: every reference is cited, every citation resolves.

A bibliography that is appended and never cited is not a bibliography. This script parses
the numbered reference list and the body of each document, extracts in-text citations, and
fails if

  - the reference numbers are not exactly 1..N in order
  - a reference is never cited
  - a citation names a number that no reference defines

Numeric bracket groups whose members fall outside 1..N are reported as non-citations and
not counted. The documents contain such groups (`L in [3,64]`, a cell `[16,48]`), and the
checker lists them so that nothing is silently discarded.

Exit 0 on pass, 1 on any failure.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPERS = HERE.parent / "papers"
DOCS = ("DELIVERABLE_1_METHODS.md", "DELIVERABLE_2_NEGATIVE.md", "E_TRICHOTOMY.md")
CITE = re.compile(r"\[(\d+(?:,\s*\d+)*)\]")
REF = re.compile(r"^(\d+)\.\s")


def check(path: Path):
    s = path.read_text()
    if "## References" not in s:
        return [f"{path.name}: no References section"], None
    body, refs_block = s.split("## References", 1)
    fails = []

    numbers, entries = [], []
    for line in refs_block.splitlines():
        m = REF.match(line)
        if m:
            numbers.append(int(m.group(1)))
            entries.append(line)
    if not numbers:
        return [f"{path.name}: no numbered references found"], None
    if numbers != list(range(1, len(numbers) + 1)):
        fails.append(f"{path.name}: reference numbers are not 1..{len(numbers)} in order: {numbers}")
    if len(set(numbers)) != len(numbers):
        fails.append(f"{path.name}: duplicate reference numbers")

    in_range, out_of_range = Counter(), Counter()
    for group in CITE.findall(body):
        nums = [int(x) for x in re.split(r",\s*", group)]
        if all(1 <= n <= len(numbers) for n in nums):
            for n in nums:
                in_range[n] += 1
        else:
            out_of_range[group] += 1

    missing = [n for n in numbers if in_range[n] == 0]
    unknown = [n for n in in_range if n not in numbers]
    for n in missing:
        fails.append(f"{path.name}: reference {n} is never cited in the text")
    for n in unknown:
        fails.append(f"{path.name}: text cites [{n}] but no such reference exists")
    return fails, {"n_refs": len(numbers), "uses": in_range,
                   "uncited": missing, "ignored": out_of_range}


def main():
    all_fails = []
    print(f"{'document':34s} {'refs':>4} {'cited':>5} {'uses':>5}  status")
    for name in DOCS:
        fails, info = check(PAPERS / name)
        if info is None:
            all_fails.extend(fails)
            print(f"{name:34s} {'-':>4} {'-':>5} {'-':>5}  FAIL")
            continue
        cited = info["n_refs"] - len(info["uncited"])
        total = sum(info["uses"].values())
        status = "PASS" if not fails else "FAIL"
        print(f"{name:34s} {info['n_refs']:>4} {cited:>5} {total:>5}  {status}")
        if info["ignored"]:
            groups = ", ".join(sorted(info["ignored"]))
            print(f"{'':34s} numeric groups outside 1..{info['n_refs']} "
                  f"(not citations): {groups}")
        all_fails.extend(fails)

    if all_fails:
        print("\nFAILURES:")
        for f in all_fails:
            print(f"  - {f}")
        return 1
    print("\nPASS: every reference is cited and every citation resolves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
