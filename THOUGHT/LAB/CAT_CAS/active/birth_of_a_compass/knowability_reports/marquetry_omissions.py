"""Direct check of every single-moment knockout against the registered rule.

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B marquetry_omissions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software
"""
from fractions import Fraction
from time import monotonic

from marquetry_bound import ROOT,PIN,open_record,KIND,TRI,LOW,moments,minimum,options,FIXED,COVER


def main():
    start = monotonic()
    data = open_record((ROOT/'marquetry.holo').read_bytes(),PIN,KIND)
    assert all(len(COVER[q])==11 for q in COVER)
    assert len(set().union(*(COVER[q] for q in FIXED)))==56
    for key in ('marquetry-code','marquetry-prose'):
        count = 0
        least = None
        for case in data[key]:
            table = {int(k):v for k,v in case['initial'].items()}
            for step in case['arms']['fixed']['trace']:
                table.update({int(k):v for k,v in step['reply'].items()})
            total = moments(case['inventory'])
            actual = Fraction(case['arms']['fixed']['decision']['price'])
            assert set(table)==set(LOW+TRI)
            for mask in TRI:
                partial = {k:v for k,v in table.items() if k!=mask}
                costs,_ = options(total,partial)
                lower = minimum({s:min(min(c) for c in choices.values())
                                 for s,choices in costs.items()})[0]
                assert lower<actual
                gap = actual-lower
                least = min(least,gap) if least is not None else gap
                count += 1
        print(key,count,'strict lower bounds, smallest gap',least,flush=True)
    print('wall',monotonic()-start)


if __name__=='__main__':
    assert __debug__
    main()
