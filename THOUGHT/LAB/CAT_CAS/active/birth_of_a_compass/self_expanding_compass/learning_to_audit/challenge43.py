"""Retest indistinguishable procedures using only reordered and reflected practice records.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter
from random import Random

from books43 import require,halves,historical
from practice43 import build_archive, replay, TRAIN, RAW
from evaluate43 import checksum


# Reflect two paid observations at the same row. OpenCode Go / DeepSeek Flash.
def mirror(book):
    def reflect(s):
        return 3 - s if s in (1, 2) else s
    return [
        (size, ok, costs[:16] + (costs[17], costs[16]),
         sites[:16] + (reflect(sites[17]), reflect(sites[16])))
        for size, ok, costs, sites in book
    ]


def challenge(grid):
    """No evaluation packet, side sequence or fresh response available here."""
    programs = [tuple(p) for cost,c,p,_,_ in grid if cost==grid[0][0] and tuple(c)==RAW]
    require(len(programs)>1,"no tie")
    _,books = build_archive()
    rng = Random(4360123)
    lo = max(p[0] for p in programs)
    hi = min(p[2] for p in programs)
    totals = [0]*len(programs)
    bill = Counter()
    log = []
    for book in books:
        # Compare two continuations of precisely the same paid block.
        width = rng.randint(lo,hi)
        base = rng.sample(book,width)
        reversed_block = mirror(base)
        require(base==mirror(reversed_block),"not an involution")
        for reflected,other in enumerate((base,reversed_block)):
            generated = (base+other)*4
            charges,decisions = [],[]
            for i,p in enumerate(programs):
                value,trail,_,work = replay(generated,RAW,p)
                charges.append(value)
                totals[i] += value
                decisions.append(checksum([a for a,_,_ in trail]))
                bill.update(work)
            log.append(dict(width=width,reflect=reflected,prices=charges,
                            distinct=len(set(decisions)),actions=checksum(decisions)))
    winner = min(range(len(programs)),key=lambda j:(totals[j],programs[j]))
    return programs[winner],dict(programs=programs,totals=totals,bill=dict(bill),log=log,
                                 separating=sum(r["distinct"]>1 for r in log))


def mirror_check():
    """Verification only. The learner has no access to the reflected job."""
    code,rule,*_ = historical()
    for i in range(6):
        (_,left),(_,right) = halves(TRAIN+10*i,384,code,rule)
        require(mirror(left)==right,"physical symmetry")
    return 6*384


if __name__=="__main__":
    from ties43 import packet
    p,d = challenge(packet("reader","development")["practice"]["grid"])
    print(p,d["programs"],d["totals"],d["bill"],d["separating"],mirror_check())
