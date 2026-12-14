"""Replay the finite tensor rank cases and isolate Lanczos initialization and local search on one fixed CNF.

FRAME: readout
OFF-FRAME: independent scoring of previously frozen predictions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose where a decision was lost and replay two computational controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear observation models and sensitivity checks on pinned computational examples
"""
from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import json
import sys

import numpy as np
import scipy

from archive import ACTIVE,HERE,check,digest,save,pack

TENSOR = "38b8c9fcbc63744578c8a88a205681b072e598f34ac258827fae15b44f075685"
TORUS = "3193321f6da7589e6f15a51bd6304b605ede2d3188656e644f83f8b80f2d8fdd"


def local(relative,pin):
    path = ACTIVE/relative
    check(digest(path.read_bytes())==pin,"Unpinned peer script")
    spec = importlib.util.spec_from_file_location("study_"+path.stem,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor():
    peer = local("c_wall_2_multitape/moonshot_core/wall3_multilevel_tensor_killcheck.py",TENSOR)
    output = StringIO()
    with redirect_stdout(output):
        check(peer.main()==0,"Tensor failed")
    return json.loads(output.getvalue())["rows"]


def starts():
    # A new module in this process only. Never edit or replace the
    # source used by the owner of the original experiment.
    peer = local("c_wall_4_weak_eth/kikuchi_torus_vs_z3_benchmark.py",TORUS)
    clauses,_ = peer.gen_barthel_3sat(500,2907,0.240,9840)
    original = peer.eigsh
    arms = [(0,0),(40,0),(0,2000),(40,2000)]
    rows = []
    for seed in range(24):
        def solve(A,**kw):
            initial = np.random.default_rng(seed).normal(size=A.shape[0])
            return original(A,**kw,v0=initial)

        peer.eigsh = solve
        soft,before,_ = peer.lanczos_mf_kikuchi_k2_seed(500,clauses)
        outcomes = []
        for steps,flips in arms:
            x,cost,_ = peer.torus_and_greedy_refine(500,clauses,soft.copy(),steps,flips)
            assignment = list(map(int,x))
            check(len(assignment)==500 and set(assignment)<={-1,1} and
                  all(v==w for v,w in zip(assignment,x,strict=True)),"Invalid spin")
            bad = sum(not any(assignment[j]==s for j,s in zip(V,S,strict=True)) for V,S in clauses)
            check(bad==cost,"Claimed reward differs")
            outcomes.append(dict(unsatisfied=bad,assignment=digest(pack(assignment))))
        check(outcomes[0]["unsatisfied"]==before,"Different seed")
        rows.append(dict(seed=seed,arms=outcomes))
        if seed in (11,23):
            print("Solved",[sum(r["arms"][j]["unsatisfied"]==0 for r in rows[-12:])
                            for j in range(4)],flush=True)
    return dict(instance=digest(pack(clauses)),keys=[list(x) for x in arms],rows=rows)


if __name__=="__main__":
    ranks = tensor()
    print("Wall 3",[(r["b"],r["trial_ranks"]) for r in ranks])
    data = dict(wall3=TENSOR,wall4=TORUS,ranks=ranks,starts=starts(),
                numpy=np.__version__,scipy=scipy.__version__,
                scripts={n:digest((HERE/n).read_bytes()) for n in ("METHOD.md","archive.py","replay_walls.py")})
    save("walls.json",sys.argv[1],data)
