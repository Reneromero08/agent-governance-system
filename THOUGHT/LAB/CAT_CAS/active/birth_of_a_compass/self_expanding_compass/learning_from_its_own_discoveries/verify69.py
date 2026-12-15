"""Score locked designs by constructing the received words, without a distance test.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from hashlib import sha256
import numpy as np
from chambers69 import index


def receipt(x):
    return sha256(x).hexdigest()


def table(panel,wires,physical):
    n = len(panel["sites"][0])
    supports = set()
    assert len(wires)<=panel["limit"]
    for w in wires:
        assert len(w)==len(set(w))==panel["arity"] and all(0<=j<n for j in w)
        supports.add(tuple(sorted(w)))
    assert len(supports)==len(wires)
    code = [list(b)+[physical[index(x,w)] for w in wires]
            for x,b in zip(panel["sites"],panel["base"],strict=True)]
    return np.asarray(code,dtype=np.int16)


def channel(code,rotate,fault):
    # Enumerate every actual error including one on the reference.
    m,n = code.shape
    assert n<=30 and np.all((0<=code)&(code<4))
    shifts = range(4) if rotate else (0,)
    edits = np.zeros((1+3*n if fault else 1,n),dtype=np.int16)
    if fault:
        for j in range(n):
            edits[1+3*j:4+3*j,j] = [1,2,3]
    enc = 4**np.arange(n,dtype=np.int64)
    keys = None
    for s in shifts:
        y = (code[:,None,:]+edits[None,:,:]+s)%4
        if rotate:
            y = (y-y[:,:,:1])%4
        v = (y@enc).ravel()
        if keys is None:
            keys = v
        else:
            assert np.array_equal(v,keys)
    # Every canonical reply has a unique (world, fault position, amount).
    order = np.argsort(keys)
    collisions = (keys[order][1:]==keys[order][:-1]).nonzero()[0]
    witness = []
    if len(collisions):
        j = int(collisions[0])
        witness = [list(divmod(int(k),len(edits))) for k in order[j:j+2]]
    return dict(ok=int(not len(collisions)),witness=witness,worlds=m,events=len(keys),
                rotated=len(keys)*len(shifts),contacts=len(keys)*n,width=n,
                decoder=receipt(keys.astype("<i8").tobytes()))


def initial(panel):
    z = np.asarray(panel["base"],dtype=np.int16)
    return dict(clean=channel(z,False,False),required=channel(z,panel["rotate"],panel["distance"]==3))


def score(panel,physical,result):
    if "plan" not in result:
        return dict(ok=0,status="unresolved")
    plan = result["plan"]
    if result["skip"]:
        assert not plan["actions"]
        ok = initial(panel)["required"]["ok"]
        return dict(ok=ok,status="retained" if ok else "premature")
    if result["prediction"]!=physical.hex():
        return dict(ok=0,status="false law")
    actual = table(panel,plan["actions"],physical)
    z = channel(actual,panel["rotate"],panel["distance"]==3)
    assert plan["ok"]==z["ok"]
    return dict(status="solved" if z["ok"] else "short",**z)
