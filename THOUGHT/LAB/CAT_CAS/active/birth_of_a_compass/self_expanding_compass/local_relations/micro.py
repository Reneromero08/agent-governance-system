"""Exhaust all small binary response maps, repetitions included, and test two independent hidden bits.

FRAME: readout
OFF-FRAME: independent logical scoring on already sealed equivalence families
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from itertools import product
from span import check,indices,infer


def evaluate(cols):
    n = len(cols)
    def zero(word):
        value = 0
        for i in indices(word):
            value ^= cols[i]
        return value==0
    space = [a for a in range(1<<n) if zero(a)]
    # The truth table of every possible character on this kernel,
    # quotienting identical restrictions by set identity.
    maps = {tuple((a&f).bit_count()%2 for a in space) for f in range(1<<n)}
    result = infer(cols,2)
    dimensions = [len(maps).bit_length()-1]
    selected = None
    for degree in (1,2,3):
        maps = {p for p in maps if not any(v and a.bit_count()<=degree
                                             for a,v in zip(space,p,strict=True))}
        dimensions.append(len(maps).bit_length()-1)
        if len(maps)==2 and selected is None:
            selected = degree
            predicted = int(result["character"],16)
            check(tuple((a&predicted).bit_count()%2 for a in space)==max(maps),"Wrong restriction")
    check(selected==result["order"] and dimensions==result["shape"],"Rank disagreement")
    check((selected is None)==(result["character"] is None),"Unjustified commitment")
    # Permute records and apply an invertible change of detector coordinates.
    other = infer([v^((v&1)<<1) for v in reversed(cols)],2)
    check(other["shape"]==dimensions and other["order"]==selected,"Order dependence")
    if selected is not None:
        reindexed = int(f"{int(other['character'],16):0{n}b}"[::-1],2)
        check(all(((a&(predicted^reindexed)).bit_count()%2)==0 for a in space),"Gauge drift")
    return selected is not None


def main():
    cases = adopted = 0
    for n in range(6):
        for row in product(range(4),repeat=n):
            cases += 1
            adopted += evaluate(row)
    one = [1,2,4,7]
    paired = infer(one+[v<<3 for v in one],2)
    check(paired["shape"]==[2,2,2,2] and paired["character"] is None,"Two characters unresolved")
    print(cases,adopted,paired["shape"])


if __name__=="__main__":
    main()
