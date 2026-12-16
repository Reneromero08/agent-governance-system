"""Independent vertex action and a two-input order test after transfer.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B vertices75.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed permutations, known control settings and a fixed output alphabet per slot
"""
from hashlib import sha256
from itertools import product, permutations
from random import Random
import json
from panels75 import HERE
from hypercube75 import Cube, CASES, E, M

VERTICES = list(product((-1,1),repeat=4))


def action(frame):
    def image(x):
        y = [0]*4
        for i,j in enumerate(frame):
            y[abs(j)-1] = x[i] if j>0 else -x[i]
        return VERTICES.index(tuple(y))
    return tuple(map(image,VERTICES))


def mul(f,g):
    return tuple(f[j] for j in g)


def inv(f):
    return tuple(f.index(j) for j in range(16))


T = list(map(action,E))
INDEX = {t:i for i,t in enumerate(T)}


def response(t,d,wrong):
    return mul(mul(d,t) if wrong else mul(t,d),t)


def reproduce(key,p,w):
    cube = Cube(*key)
    def triple(row,s):
        x,y,z = [row[j] for j in s]
        return mul(T[cube.F[INDEX[mul(x,inv(y))]]],z)
    def word(h,d,wrong):
        row = [mul(T[a],T[h]) for a in cube.x[0]]
        vals = [mul(a,T[d]) for a in row]
        for k,s in enumerate(p["refs"]):
            vals.append(response(triple(row,s),T[d],wrong and k==0))
        for t,i in zip(p["triples"],p["pick"],strict=True):
            vals.append(mul(triple(row,list(permutations(t))[i]),T[d]))
        return [INDEX[v] for v in vals]
    for wrong,name in [(False,"good"),(True,"bad")]:
        assert [word(h,d,wrong) for h,d in w["worlds"]]==w[name]
    assert all(sum(a!=b for a,b in zip(x,w["shared"],strict=True))==1 for x in w["bad"])


def run():
    assert len(INDEX)==384 and T[0]==tuple(range(16))
    assert all(mul(x,y)==T[M[i][j]] for i,x in enumerate(T) for j,y in enumerate(T))
    raw = (HERE/"witness75.json").read_bytes()
    assert sha256(raw).hexdigest()=="a8aed33a1349a51552b4aa7cb9c7326f5b6baf29b2129a55156b8f9b63399574"
    w = json.loads(raw)
    a = (HERE/"axes75.json").read_bytes()
    assert sha256(a).hexdigest()==w["parent"]
    for key,pack,group in zip(CASES,json.loads(a)["rows"],w["rows"],strict=True):
        for plan,rec in zip(pack["plans"],group,strict=True):
            reproduce(key,plan,rec)
    # Additional calibration assumption. The operator can set t and d.
    # The observer sees only the equality of outputs within each slot.
    u = action((2,3,1,4))
    c = action((2,1,3,4))
    inputs = [(T[0],c),(u,mul(inv(u),c))]
    rng = Random(7511)
    for mask in product((False,True),repeat=3):
        seen = []
        for bit in mask:
            alphabet = rng.sample(range(384),384)
            seen.append([alphabet[INDEX[response(t,d,bit)]] for t,d in inputs])
        assert tuple(a==b for a,b in seen)==mask
    print("384 distinct vertex actions, 147456 products, 4 word pairs, 8 orientation masks")


if __name__=="__main__":
    run()
