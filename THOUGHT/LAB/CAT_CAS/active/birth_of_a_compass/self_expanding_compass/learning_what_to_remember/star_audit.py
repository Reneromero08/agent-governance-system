"""Check the lifting of disjoint rival regions to the abstract lower bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_star.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect a geometric obstruction and price the next observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched two-law binary games and four specific representative worlds
"""
from sys import argv
from itertools import product
from evidence import check,seal,source
from loan_cold import NET,current
from verify_reader import theorem
from build_query import Bank
from isolate_rivals import pack
from law_devices import PIN,bit,load

LAW = 'e8e352e301971952e51265c1c3ac9e2980efa115bb8ade09d1719342bb92d57a'


def audit(owner,n,seen,cert):
    center = cert['center']
    rivals = cert['rivals']
    s,d,r = center
    check(tuple(center) in seen and s.bit_count()<=2 and rivals
          and cert['lower']==r+len(rivals),'Bad center')
    assigned = {s}
    covered = 0
    for a,b,t,region in rivals:
        label = a if a.bit_count()<=2 else 0
        check((a,b,t) in seen and label not in assigned and region
              and not region&covered,'Non-distinct or overlapping rivals')
        assigned.add(label)
        covered |= region
    coords = [i for i in range(n) if s>>i&1]
    actual = [0]*len(rivals)
    # Includes forbidden masks. A lower bound in this easier game
    # also applies when questions must be legal and unrepeated.
    for q in range(1<<n):
        cell = 0
        for j in coords:
            cell = 2*cell+((q>>j)&1)
        z = bit(owner,d,s,q)
        hits = 0
        for i,(a,b,t,region) in enumerate(rivals):
            if z!=bit(owner,b,a,q):
                actual[i] |= 1<<cell
                hits += 1
        check(hits<=1,'One query touched two rivals')
    check(all(not a&~b[3] for a,b in zip(actual,rivals,strict=True)),'Unsafe projection')
    return actual


def main(mode):
    _,reader = current()
    owner = load()
    record,lock = theorem('StarBound',LAW,['cost','isolation','impossible','fixedList'],
                          ('Fits 2 3 4','Fits 2 3 5'))
    n = 6
    totals = [0,0,0]
    for a,b,d,f,g in product(range(n),range(n),range(2),range(4),range(4)):
        if a>=b:
            continue
        s,t = 1<<a,1<<b
        big = s|t|(1<<next(i for i in range(n) if i not in (a,b)))
        seen = [(s|t,d,2),(s,f,0),(t,g,0),(big,d,0)]
        cert = pack(Bank(reader,n,seen))
        check(cert['lower']==5,'Star not recognized')
        audit(owner,n,seen,cert)
        totals[0] += 1
        for i in range(1,4):
            partial = seen[:i]+seen[i+1:]
            check(pack(Bank(reader,n,partial))['lower']<=4,'Unjustified third rival')
            totals[1] += 1
        changed = seen[:-1]+[(big,1-d,0)]
        check(pack(Bank(reader,n,changed))['lower']<=4,'Ignored changed geometry')
        totals[2] += 1
    print(record['status'],totals,flush=True)
    seal('star_rule.holo',mode,dict(reader=NET,proof=record,guard=lock,owner=PIN,tests=totals,
         inputs=source('star_audit.py','isolate_rivals.py','verify_reader.py','law_devices.py',
                       'build_query.py','loan_cold.py')))


if __name__=='__main__':
    main(argv[1])
