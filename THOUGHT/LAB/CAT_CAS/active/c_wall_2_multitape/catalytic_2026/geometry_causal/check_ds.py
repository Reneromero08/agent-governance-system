"""Independently score the m=5 pencil law by formal polynomial minors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B check_ds.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: finite m5 plane law independent scoring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous D5 labels and symbolic rank only
"""
from collections import Counter
from functools import reduce
from hashlib import sha256
from itertools import combinations, permutations
import json
from operator import xor
from pathlib import Path

DS = Path(__file__).resolve().parent.parent / "m5_plane_law"


def load(name, digest):
    raw = (DS / (name+".json")).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("changed DS input "+name)
    return json.loads(raw)


def slots(w):
    chunks = [(w >> (5*j)) & 31 for j in range(5)]
    return chunks + [reduce(xor, chunks)]


def rank(u, v):
    # Determinant expansion in GF(2)[x]. A polynomial is a coefficient
    # bitset. Multiply each term by the selected entry u_ij + x*v_ij.
    for r in range(5, 0, -1):
        for rows in combinations(range(5), r):
            for cols in combinations(range(5), r):
                det = 0
                for perm in permutations(cols):
                    prod = 1
                    for i, j in zip(rows, perm):
                        k = 5*i+j
                        prod = (prod if u>>k & 1 else 0) ^ (prod<<1 if v>>k & 1 else 0)
                        if not prod:
                            break
                    det ^= prod
                if det:
                    return r
    return 0


def score(manifest, saved):
    counts = Counter()
    rows = saved["entries"]
    for e, row in zip(manifest["entries"], rows, strict=True):
        u,v = e["u"], e["v"]
        if e["id"] != row["id"] or [u,v] != [int(x,16) for x in row["words_hex"]]:
            raise ValueError("case mismatch")
        a,b,d = map(slots, (u,v,u^v))
        z = sum(x == y == 0 for x,y in zip(a,b))
        r = rank(u,v)
        p = {sum(n*(n-1)//2 for n in Counter(x+y).values())%2
             for x,y in combinations((a,b,d),2)}
        truth = row["status"] == "UNSAT"
        counts[f"z{z}_r{r}_{row['status']}"] += 1
        counts["rank_errors"] += (r == 5-z) != truth
        counts["det_errors"] += (r == 5) != truth
        counts["parity_errors"] += (len(p)>1) != truth
    return dict(counts)


if __name__ == "__main__":
    result=load("m5_plane_law_results","d3b5bf85fb9ae886369a54648a492ceed13e48a4a344d86df19553c97b7e5bdb")
    load("candidate_laws","792978cd920ba58e28d7fead22987743810e058c1ed398dbddb2dfd32375842f")
    for group, name, digest in [
        ("heldout","heldout_manifest","e08f532469b68c8486ae50be98abdb0e8cd26a2bdb869e5d7a41134b04b1921e"),
        ("supplemental_validation","validation_manifest","6a10ef309b7f67147572b29e9792b0fe930b609a42a9d49e256b657a9597eee2"),
    ]:
        print(group, score(load(name,digest),result[group]))
