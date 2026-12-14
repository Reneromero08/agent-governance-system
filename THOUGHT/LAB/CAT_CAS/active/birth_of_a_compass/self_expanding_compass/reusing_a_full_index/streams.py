"""Fresh evaluation problems. No hidden construction, topology or endpoint is shared with the planner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language
"""
from itertools import combinations
from random import Random
from runpy import run_path

import networkx as nx

from cursors import PREV,check,circuit,random_case

network = run_path(str(PREV/"worlds.py"),run_name="previous_network_builder")["network"]
GENERATED = ("bounded","rank","nullity","generated")


def tasks(cohort):
    check(cohort in (0,1) and nx.__version__=="3.6.1","Wrong fixtures")
    families = (((nx.frucht_graph,4),(nx.pappus_graph,3),(nx.icosahedral_graph,3)),
                ((nx.chvatal_graph,4),(nx.moebius_kantor_graph,4),(nx.heawood_graph,4)))
    cases = []
    for builder,steps in families[cohort]:
        graph = nx.convert_node_labels_to_integers(nx.cartesian_product(builder(),nx.path_graph(steps)))
        for pair in Random("tap-"+builder.__name__).sample(list(combinations(range(len(graph)),2)),12):
            cases.append((builder.__name__,pair,graph))
    for i in range(24):
        rng = Random(9162008+500*cohort+i)
        n = rng.randrange(46,62) if not cohort else rng.randrange(62,84)
        m = n+rng.randrange(45,59)
        graph = nx.Graph()
        for j in range(1,n):
            graph.add_edge(j,rng.randrange(j))
        while graph.size()<m:
            graph.add_edge(*rng.sample(range(n),2))
        cases.append(("generated",tuple(rng.sample(range(n),2)),graph))
    cases += [("bounded",v,None) for v in range(36)]
    cases += [(name,j,None) for name in ("rank","nullity") for j in range(6)]
    Random(6176593+cohort).shuffle(cases)
    check(len(cases)==108,"Missing problem")
    return cases


def prepare(cohort,i,task):
    kind,value,g = task
    seed = 92408301+400*cohort+i
    if g is not None:
        return network(560+cohort,i,g,value),None
    m = (94 if not cohort else 120)+value%18
    if kind=="bounded":
        # Decouple the length cycle from the tap count.
        length = 1+((value//6+5*(value%6))%6)
        return circuit(seed,m,m//2,length)
    r = 5+value if kind=="rank" else m-4-value
    return random_case(r,m-r,seed),None
