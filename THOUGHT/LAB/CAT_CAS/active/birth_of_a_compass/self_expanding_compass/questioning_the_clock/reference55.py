"""Scalar enumeration and edge counts adapted from OpenCode Go DeepSeek Flash work reports.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product


def oracle(d,p,ms,events,targets):
    # Enumerate the actual signed words with multiplicity, including
    # free unseen cells. Keep repeated predictions from different words.
    predictions = Counter()
    changes = [None]+[(m*d,k) for m in ms for k in range(m*d)]
    for word in product((-1,1),repeat=d):
        for change in changes:
            def value(t):
                y = word[t%d]*p**((t//d)%2)
                return -y if change and t%change[0]==change[1] else y
            if all(x==value(t) for t,x in events):
                predictions[tuple(value(t) for t in targets)] += 1
    return predictions


def edges(events,d,p):
    # Group by normalized sign. Repeated observations in a group with
    # k vertices contribute k-1 independent matches and k*(k-1)/2 edges.
    sizes = Counter()
    last = {}
    direct = repeats = pairs = 0
    for t,x in events:
        q,j = divmod(t,d)
        v = p**(q%2)*x
        direct += last.get(j)==(q-1,v)
        last[j] = q,v
        pairs += sizes[j,v]
        repeats += sizes[j,v]>0
        sizes[j,v] += 1
    return direct,repeats,pairs,len(sizes)-len(last)
