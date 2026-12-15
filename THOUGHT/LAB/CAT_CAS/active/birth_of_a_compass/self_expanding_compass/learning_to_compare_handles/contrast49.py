"""A signed pair of equality tests for opaque handles.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product,combinations


def contrast(handles,feature,eq):
    i,j = feature
    if not (0<=i<j<len(handles)):
        return 0
    left = bool(eq(handles[i],handles[j]))
    right = bool(eq(handles[-1-i],handles[-1-j]))
    return int(left)-int(right)


def read(handles,feature):
    calls = [0]
    def counted_eq(a,b):
        calls[0] += 1
        return a==b
    value = contrast(handles,feature,counted_eq)
    return value,calls[0]


def test():
    total = 0
    for n in range(2,7):
        for row in product((0,1),repeat=n):
            h = [[b] for b in row]
            for i,j in combinations(range(n),2):
                expected = int(h[i]==h[j])-int(h[-1-i]==h[-1-j])
                if (read(h,(i,j))!=(expected,2) or
                    read(h[::-1],(i,j))!=(-expected,2) or
                    read([["yx"[b]] for b in row],(i,j))!=(expected,2) or
                    read(h,(0,n))!=(0,0)):
                    raise ValueError("contrast disagreement")
                total += 1
    print("exhaustive binary comparisons",total)


if __name__=="__main__":
    test()
