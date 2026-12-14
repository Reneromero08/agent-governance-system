"""Run the pinned Wall 1 Gen-4 code on co-membership with charged neighbors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lazy242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from importlib.util import module_from_spec, spec_from_file_location
from functools import lru_cache

from compass_lazy import Local, borrow
from partial242 import Meter, FIRST, WIDTH
from peel227 import HERE, need, digest

ROOT = HERE.parents[2]/"c_wall_1_stconn/moonshot_core"
FILES = {
    "core_wall1_harness.py":"9d57f54eafaf86a45f58d0652b8dc0b03868886d2651830bf5e743ecde005de0",
    "candidates/cand_stconn_eigen_buddy_gen4_distilled.py":
        "cf0b27f7bd2fd5c25adad88b4cb1e0611f242bd7079e4995c5bb3247ba3b3c21",
}


@lru_cache(None)
def modules():
    def fetch(file):
        path = ROOT/file
        need(digest(path.read_bytes())==FILES[file], "Changed Gen-4 dependency")
        spec = spec_from_file_location(path.stem,path)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    return tuple(fetch(file) for file in FILES)


class Charged:
    """Graph service, separate from the candidate. Charge every demanded row."""
    def __init__(self, reader, counter):
        self.n = len(reader.tags)
        self.reader = reader
        self.counter = counter
        self.rows = {}

    def row(self,u):
        self.counter.tick()
        if u not in self.rows:
            found = self.reader.resolve(u,direct=True)
            self.rows[u] = tuple(j for j in range(self.n) if j!=u and j in found)
        return self.rows[u]

    def out_degree(self,u):
        return len(self.row(u))

    def out_neighbor(self,u,k):
        return self.row(u)[k]

    in_degree = out_degree
    in_neighbor = out_neighbor


def trial(archive, s, t):
    core,gen4 = modules()
    cost, count = core.SpaceMeter(), core.StepCounter()
    paid = Meter(archive.read)
    with borrow(bytearray(i>=FIRST for i in range(archive.n))) as tags:
        reader = Local(tags,WIDTH,paid.probe)
        graph = Charged(reader,count)
        result = gen4.solve_stconn(graph,s,t,cost,count)
        cost.assert_balanced()
        need(len(paid.calls)==reader.price()[1], "Gen-4 sensor meter")
        stats = dict(s=s,t=t,found=result,rows=len(graph.rows),ops=count.ops,
                     wave=reader.price())
    return stats,graph.rows


def benchmark(archive):
    # Endpoints are fixed by ID before grading. No rewiring or new levels.
    trials, seen = [], {}
    for offset in (1,FIRST):
        for i in range(archive.n):
            out,rows = trial(archive,i,(i+offset)%archive.n)
            trials.append(out)
            for j,row in rows.items():
                need(seen.setdefault(j,row)==row, "Neighbor drift")
    return trials, seen
