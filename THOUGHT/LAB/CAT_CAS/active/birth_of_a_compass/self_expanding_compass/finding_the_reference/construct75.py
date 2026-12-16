"""Ask the isolated receiver for each step before seeing any repair outcome.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from itertools import permutations
from subprocess import Popen, PIPE
from contextlib import contextmanager
import json
import sys

from panels75 import Lab, HERE, stamp


@contextmanager
def receiver():
    with Popen([sys.executable,"-IB",str(HERE/"reader75.py")],text=True,
               stdin=PIPE,stdout=PIPE) as p:
        def send(op,*args):
            print(json.dumps([op,args],separators=(",",":")),file=p.stdin,flush=True)
            return json.loads(p.stdout.readline())
        try:
            yield send
        finally:
            p.stdin.close()
            assert p.wait()==0


def design(lab,send,group,quotas):
    plan = send("layout",lab.width,group,quotas)
    if not plan:
        return None
    refs,triples = plan
    view = lab.align(group[0])
    asks = send("project",view,triples)
    projections = []
    replies = []
    for abc,ids in zip(triples,asks,strict=True):
        projections.append([[view[i][j] for j in abc] for i in ids])
        replies.append([lab.reply(t,ids) for t in permutations(abc)])
    pick = send("orient",projections,replies)
    return dict(group=group,refs=refs,triples=triples,pick=pick,slice=stamp(view),
                local=sum(map(len,asks))*6,queries=stamp([projections,replies]))


def construct(key,seed,program,learned,send):
    lab = Lab(key,seed,program)
    rows = lab.turn()
    rule,*quotas = learned
    blocks = send("groups",lab.q,rows,rule)
    twin = send("groups",lab.q,lab.turn(again=True),rule)
    rivals = [send("groups",lab.q,rows,k) for k in range(6) if k!=rule]
    eligible = [v for v in blocks if len(v)>=4]
    # First eligible block is primary. Additional designs for tied frames
    # are sealed together and never rescue a missed primary decision.
    plans = [design(lab,send,g,quotas) for g in eligible]
    return dict(key=list(key),rows=stamp(rows),blocks=blocks,twin=twin,
                rivals=rivals,plans=plans,paid=len(rows),aligned=lab.m)
