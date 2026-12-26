"""Enumerate the adaptive comparison histories and check surviving cycles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import sys

from cycles import check_graphs
from individuals import assignments
from layouts import fits, moves, neighbors, reply, require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"probing_cycles"))
from question_plan import bench


def sources():
    files = ("PROTOCOL.md", "census.py", "cycles.py", "individuals.py", "layouts.py")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in files}


def sweep(m):
    log, witness = sha256(), sha256()
    level = {()}
    reports = []
    for k in range(m+2):
        groups = defaultdict(list)
        children = set()
        decisions = fallbacks = alternatives = 0
        budget = m+1-k
        for state in sorted(level):
            require(fits(m, state), "Empty class")
            graph = neighbors(m, state)
            groups[graph].append(state)
            log.update(repr((k, state, graph)).encode("ascii"))
            if not budget:
                continue
            for options in moves(m, state):
                choice = reply(m, options)
                decisions += 1
                fallbacks += choice
                alternatives += len(options)
                children.add(options[choice])
                log.update(repr((options, choice)).encode("ascii"))
        checks = check_graphs(groups, budget)
        # One representative per graph and depth. Check every edge of
        # that representative by a separate individual-address solver.
        edges = sum(assignments(m, groups[h][0], h, witness) for h in sorted(groups))
        reports.append(dict(depth=k, states=len(level), graphs=len(groups),
                            decisions=decisions, fallbacks=fallbacks, answers=alternatives,
                            layout_witnesses=edges, **checks))
        print(m+3, reports[-1], flush=True)
        level = children
    require(sum(item["acyclic_labelings"] for item in reports) == (504 if m == 4 else 0),
            "Unexpected exception count")
    return dict(levels=reports, digest=log.hexdigest(), placements=witness.hexdigest())


def evaluate():
    pinned = sources()
    panels = {str(m+3): sweep(m) for m in (4, 8)}
    require(sources() == pinned, "Inputs changed")
    return dict(sources=pinned, panels=panels)


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"census.json"), options.write)
