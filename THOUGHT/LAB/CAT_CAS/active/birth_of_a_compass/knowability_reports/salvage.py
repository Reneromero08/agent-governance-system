"""Reuse without a route prior. The repair loop sees only names and failures.

FRAME: readout
OFF-FRAME: arbitrary current permutation with fixed calibration history
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_salvage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate calibration programs from failures of reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""


def synthesize(names,challenge):
    codes = dict.fromkeys(names,0)
    failures = []
    while True:
        bad = challenge(codes)
        if bad is None:
            break
        a,b = bad
        assert a<b and codes[a]==codes[b]
        failures.append([a,b])
        codes[b] += 1
    bits = max(codes.values()).bit_length()
    probes = [[x for x in names if codes[x]>>j&1] for j in range(bits)]
    return probes,failures


def examiner(names,words,labels):
    # The first conflict cannot move to an earlier upper endpoint under
    # the registered update. Only that endpoint's code changes.
    start = 0
    def challenge(codes):
        nonlocal start
        for j in range(start,len(names)):
            b = names[j]
            for i in range(j):
                a = names[i]
                if words[a]==words[b] and labels[a]!=labels[b] and codes[a]==codes[b]:
                    start = j
                    return a,b
        return None
    return challenge


def reverse_order_example():
    labels = [0,1,0,1]
    order = [(1,2),(0,1),(0,3),(2,3),(1,2),(2,3)]
    codes = [0]*4
    for a,b in order:
        assert codes[a]==codes[b] and labels[a]!=labels[b]
        codes[b] += 1
    assert codes==[0,1,2,3]
    names = list(range(4))
    rows,_ = synthesize(names,examiner(names,[0]*4,labels))
    assert rows==[[1,3]]
    return dict(labels=labels,other_order=order,other_codes=codes,ordered_masks=rows)
