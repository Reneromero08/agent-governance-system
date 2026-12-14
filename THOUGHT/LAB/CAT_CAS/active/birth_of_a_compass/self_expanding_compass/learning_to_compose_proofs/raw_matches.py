"""Reproduce the small raw proof transfer in an isolated process.

FRAME: bridge
CONSTRUCTION INPUTS: exact Gaussian contradiction, matchings, optional learned schedule
VERIFICATION INPUTS: individual 16-row replay and exact Boolean readouts
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import json
import sys

from program import propose, decode, screen
from relations import basis, parts, pack_word, need

PARENT = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PARENT/"learning_from_contradictions"))
sys.path.insert(0,str(PARENT.parent/"neon_compass_aids"/"knowability_bridge"))
import compass_dual_proof_engine as ne
import cycles
import generator
import witness
from wall_loop import solve

ENGINE = "06943a09fa8922ce779947ff16fb3db251250bb7a598e5a6ed13bc846d519c61"


def denied(*args,**kwargs):
    raise RuntimeError("no template catalog or old solution")


def first(mask):
    for a in range(1,4096):
        if a in mask:
            continue
        for b in range(a+1,4096):
            if b not in mask and b < (a^b) and (a^b) not in mask:
                return (a,b,a^b)
    raise ValueError("no usable plane")


def raw(cols):
    blocks = [cols[j:j+4] for j in range(0,16,4)]
    slots,rhs,rx = ne.build_peeled_eval_table(blocks,4,10)
    ok,proofs = ne.f2_check_with_dual_proof(slots,rhs,5,1024)
    if ok:
        return [],[]
    proof = proofs[0]
    need(ne.verify_raw_dual_proof(slots,rhs,proof,5,1024),"not a contradiction")
    pairs = []
    for j in range(5):
        groups = defaultdict(list)
        for k,i in enumerate(proof):
            groups[slots[i][j]].append(k)
        pairs.append([e for g in groups.values() for e in zip(g[::2],g[1::2],strict=True)])
    return proof,cycles.compile_edges([rx[i][1] for i in proof],pairs)


def play(arm,code):
    mask,trace = set(),[]
    rules,order = decode(code)
    while True:
        p = first(mask)
        hits,cost = generator.solve_plane(p,mask,limit=1)
        k = witness.sums(hits[0])
        cols = generator.quotient(k)
        proof,residues = raw(cols) if arm!="direct" else ([],[])
        event = dict(start=hits[0],cost=cost,raw=len(proof),residues=residues,
                     proof_hash=sha256(json.dumps(proof).encode()).hexdigest(),new=[])
        trace.append(event)
        if arm=="direct":
            words = sorted(k-{0})
        elif not residues:
            words = []
        elif arm=="span":
            words = sorted(witness.sums(basis(residues))-{0})
        elif arm=="learned":
            gs = [parts(w,4) for w in basis(residues)]
            words = [pack_word(row,4) for row,_ in propose(gs,0,order[-1]//2)
                     if screen(rules[0],row,0)]
        else:
            words = residues
        for w in words:
            if w in mask:
                continue
            vals = cycles.parts(w)
            g,*js = [i for i,x in enumerate(vals) if x]
            vs = [vals[i] for i in js]
            if len(basis(vs))!=len(vs):
                continue
            # Joint cycle constraints never authorize an individual ban.
            # Reconstruct a separate complete proof for every proposed word.
            xs,pairs = witness.replay(cols,[g,js,vs])
            need(cycles.compile_edges(xs,pairs)==[w],"wrong isolated word")
            mask,new = cycles.learn([(xs,pairs)],mask)
            event["new"].extend(new)
            if arm=="one":
                break
        if not event["new"]:
            if proof:
                return dict(stalled=True, trace=trace)
            exact,tables = solve(hits[0])
            need(exact==cols and len(tables)==5,"not solved")
            return dict(stalled=False,trace=trace,columns=cols,
                        trials=sum(e["cost"].get("trials",0) for e in trace))


if __name__=="__main__":
    need(sha256(Path(ne.__file__).read_bytes()).hexdigest()==ENGINE,"changed raw solver")
    witness.templates=witness.rejected=witness.reference=witness.folded=denied
    code = json.load(sys.stdin)
    result = {arm:play(arm,code) for arm in ("one","raw","span","direct","learned")}
    print(json.dumps(result))
