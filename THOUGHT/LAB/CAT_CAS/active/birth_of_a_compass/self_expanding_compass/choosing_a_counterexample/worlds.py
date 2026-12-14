"""Fresh diagnostic stream and separate transfer populations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use previous corrections to predict what disagreement will expose an inadequate reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite directed record families with a supplied physical veto in software
"""
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent/"learning_the_objects"
sys.path.insert(0,str(PREVIOUS))
from populations import batch,random_graph,valid

NAMES = ("heawood_graph","pappus_graph","desargues_graph","dodecahedral_graph",
         "hoffman_singleton_graph","tutte_graph","icosahedral_graph","chvatal_graph",
         "frucht_graph","truncated_cube_graph","truncated_tetrahedron_graph")


def development():
    rng = Random(33619052)
    for k in range(4096):
        n = 8+k%4
        yield random_graph(n,rng,2+(k//4)%5,3+(k//20)%5)


def transfer():
    import networkx as nx
    for idx,name in enumerate(NAMES):
        graph = getattr(nx,name)()
        n = len(graph)
        if n<=11 or n in (16,48,128):
            raise ValueError("Population overlap")
        for trial in range(40):
            rng = Random(812847+1000*idx+trial)
            labels = list(range(n))
            rng.shuffle(labels)
            rename = dict(zip(graph,labels,strict=True))
            rows = []
            for a,b in graph.edges():
                u,v = sorted((rename[a],rename[b]))
                rows.extend([(u,v)]*rng.randint(1,6))
                if u and v!=n-1 and rng.randrange(2):
                    rows.extend([(v,u)]*rng.randint(1,3))
            rng.shuffle(rows)
            yield name,valid(n,rows)
    for n in (15,33,73,151,257):
        for degree in (4,10):
            rng = Random(3345973+30*n+degree)
            for k in range(32):
                yield f"random_{n}_{degree}",random_graph(n,rng,6,degree)
