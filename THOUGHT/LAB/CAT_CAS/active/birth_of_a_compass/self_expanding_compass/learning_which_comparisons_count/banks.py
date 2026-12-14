"""Generate and scramble measurement banks independently from the ordering mechanism.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from random import Random
import networkx as nx

from rank_orders import check
from cursors import circuit,random_case
from streams import network

PRIMARY = ("binary","network")


def tasks(c):
    check(c in (0,1) and nx.__version__=="3.6.1","Wrong challenge version")
    specs = [(name,i) for name,n in (("binary",64),("network",32),("short",8),("long",8),
             ("rank",4),("nullity",4),("early",12),("late",12)) for i in range(n)]
    Random(818234+c).shuffle(specs)
    return specs


def build(c,task):
    name,i = task
    key = 1270132+10000*c+200*("binary","network","short","long","rank","nullity",
                              "permuted").index("permuted" if name in ("early","late") else name)+i
    rng = Random(key)
    m = rng.randrange(96,112) if not c else rng.randrange(112,129)
    if name=="network":
        n = rng.randrange(64,75,2) if not c else rng.randrange(76,87,2)
        while True:
            g = nx.random_regular_graph(3,n,seed=rng)
            if not nx.is_connected(g):
                continue
            src = rng.randrange(n)
            distances = nx.single_source_shortest_path_length(g,src)
            candidates = [j for j,v in distances.items() if v==5]
            if not candidates:
                continue
            pair = (src,rng.choice(candidates))
            return network(key,i,g,pair),(g,pair),None
    if name in ("rank","nullity"):
        r = 6+i if name=="rank" else m-5-i
        return random_case(r,m-r,key),None,None
    k = {"short":1+i%4,"long":6}.get(name,5)
    bank,witness = circuit(key,m,m//2,k)
    if name in ("early","late"):
        columns = bank[-1]
        rest = [j for j in range(m) if j not in witness]
        sequence = witness+rest if name=="early" else rest+witness
        bank[-1] = [columns[j] for j in sequence]
        witness = list(range(k) if name=="early" else range(m-k,m))
    return bank,None,witness
