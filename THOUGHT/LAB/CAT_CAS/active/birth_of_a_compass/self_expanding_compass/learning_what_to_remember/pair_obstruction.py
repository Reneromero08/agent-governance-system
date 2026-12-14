"""Audit sealed losses for an unavoidable rival under every legal continuation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from sys import argv
from collections import Counter
from evidence import check,ident,take,seal,source
from inverse_cold import current,NET
from inverse_trial import fixtures
from law_devices import load,bit
from pair_language import machines,cells,suffix,Fiber

SMALL = '9188beba68e768d94b3994e5039df0b1181a0eb22f332e9550b59ea39208dedf'
BIG = '44f4275282c4b43a10809c477826720fd4776b6dbb20e63ee27a7931c497bffa'


def explain(reader,owner,bank,row,true):
    n = row['n']
    log = row['prefix']
    used = set(dict(log))
    future = sum(i>=len(log) for i in row['flips'])
    truth = true,row['d'],2-sum(i<len(log) for i in row['flips'])
    check(list(truth) in row['family'],'Actual world absent')
    ordered = sorted((v for v in row['family'] if v[0]!=true and v[2]>=future),
                     key=lambda v:(-v[2],v[1]!=truth[1],(v[0]^true).bit_count()))
    for rival in ordered:
        s,d,r = rival
        shape = tuple(x.bit_count() for x in cells(n,true,s))
        count,_ = suffix((bank[truth[1]],bank[d]),shape,6)
        # Used questions distinguish at most four times, by the triangle
        # inequality. Two additional masks are illegal at the endpoints.
        if count>8:
            continue
        fiber = Fiber(bank,n,truth,rival,6,used)
        if fiber.size+future>r:
            continue
        legal = [fiber.select(j) for j in range(fiber.size)]
        check(len(legal)==len(set(legal)) and all(bit(owner,d,s,q)!=bit(owner,truth[1],true,q)
              for q in legal),'Wrong disagreement')
        if n<=10:
            check(sorted(legal)==[q for q in range(1,(1<<n)-1) if q not in used
                  and bit(owner,d,s,q)!=bit(owner,truth[1],true,q)],'Bad counting')
        return [truth,rival,legal,future]
    return None


def main(mode):
    _,reader = current()
    owner = load()
    bank = machines(reader)
    result = []
    for wide,pin,name in ((False,SMALL,'score28'),(True,BIG,'wide28')):
        sizes = (16,32,64,128) if wide else (7,8,9,10)
        fixtures_by_id = {(seed,h):s for n in sizes for seed,d,s,q,f,h in fixtures(owner,reader,n,wide)}
        records = take(name+'.holo',pin)['records']
        totals = Counter()
        facts = []
        for p in records:
            if p['scores']['learned'][0]:
                continue
            key = p['seed'],p['blocks']
            witness = explain(reader,owner,bank,p,fixtures_by_id[key])
            saved = any(v[0] for v in p['scores'].values())
            if witness:
                check(not saved,'Witness contradicts other method')
            state = ('identical' if not witness[2] else 'covered') if witness else (
                     'recovered' if saved else 'open')
            totals[p['blocks'],state] += 1
            facts.append([key,state,witness])
        print(name,sorted(totals.items()),flush=True)
        result.append(dict(pin=pin,totals=sorted(totals.items()),examples=facts))
    seal('obstruction28.holo',mode,dict(reader=NET,results=result,
         inputs=source('pair_obstruction.py','pair_language.py','inverse_trial.py',
                       'inverse_cold.py','law_devices.py')))


if __name__=='__main__':
    main(argv[1])
