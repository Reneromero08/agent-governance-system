"""Replay the learned map without the archive's authority or cost tables.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh memory242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 measure prior information for reliable 94-sample navigation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import permutations
from random import Random

from arrival242 import fixed,price,final_groups
from bound235 import load,pins
from check_gap242 import read_rows
from check_memory242 import lower,upper
from check_reliable242 import PrefixAudit
from compass_reliable import Planner,run_live
from gap242 import grade_readings,SRC
from learn_prior242 import anonymous,binding,learn,shared_word,unpack_word,vetoes,viable
from partial242 import Archive,FIRST
from peel227 import HERE,digest,encoded,need,save
from prior_codec242 import acquire,encode,decode,fit,rank_set,unrank_set
from reliable242 import ring,choose_second
from trace_order242 import Grade,pack,unpack,seal

PACKET = "compass242.prior"


def train(a):
    first = {}
    def read(i,k):
        entry = a.read(i,k)
        if k==0:
            first[i] = entry
        return entry
    log = run_live(a.n,read,fixed(range(a.n)),False)
    # The learner receives only the first site from this completed stream.
    def cached(i,k):
        need(k==0,"Second site in training")
        return first[i]
    boxes = acquire(a.n,cached,range(a.n))
    mask,blocked,third,counts = learn(a.n,boxes)
    packet,stats = encode(a.n,{i:boxes[i] for i in mask})
    return log,boxes,mask,blocked,third,counts,packet,stats


def proposals(n):
    rng = Random(242)
    for d in (1,-1):
        for i in range(n):
            seq = ring(n,i,d)
            yield "ring",seq
            perm = rng.sample(range(FIRST),FIRST)+rng.sample(range(FIRST,n),n-FIRST)
            yield "renamed",[perm[k] for k in seq]
    for i,j in permutations(range(n),2):
        yield "pairs",[i]+[v for v in ring(n,j,1) if v!=i]


def replay(a,packet):
    # Discard all training state at the interface. Each run pays anew.
    planner = Planner(decode(a.n,packet))
    logs = []
    for key,request in proposals(a.n):
        order,skipped = choose_second(request,planner)
        log = run_live(a.n,a.read,fixed(order),True)
        need([t[0] for t in log[:2]]==[request[0],request[1+skipped]],"Opening changed")
        logs.append((key,request[:2],[skipped],pack(log)))
    return logs


def families(rules):
    return {frozenset(r[0]):viable(r) for r in rules}


def run(write):
    with Archive() as a:
        initial,boxes,mask,blocked,third,counts,packet,stats = train(a)
    rules = decode(a.n,packet)
    print("First run",price(initial),"mask",len(mask),"packet",stats,flush=True)
    need(vetoes(rules)==blocked,"Wrong veto relation")
    # A separate trial tests acquisition given the addresses, with no
    # access to the other first sites through the calibration callback.
    mask_rank = rank_set(a.n,mask)
    recovered = unrank_set(a.n,len(mask),mask_rank)
    with Archive() as fresh:
        sparse = acquire(fresh.n,fresh.read,recovered)
        need(encode(fresh.n,sparse)==(packet,stats),"Sparse fit changed")
    need(families(rules)==families(fit(a.n,sparse)),"Codec changed the plan")
    with Archive() as live:
        logs = replay(live,packet)
    snapshot = seal(logs)
    print("Sealed",len(logs),snapshot,flush=True)
    # Independent audits begin only after the ordering and query digests.
    judge = Grade()
    with Archive() as check:
        rows = read_rows(check)
        proof = load("gap_witness242.json")
        restrictions = list(lower(check,rows,proof,boxes,blocked,third))
        suffices = upper(check,boxes,rules)
    minimum = sum(len(r["base"])+r["additional"] for r in restrictions)
    need(minimum==len(mask),"Calibration gap")
    capacities = binding(a.n,rules)
    template,names = anonymous(rules)
    word = shared_word(a.n,template,names)
    need(families(unpack_word(a.n,template,word))==families(rules),"Shared decoder")
    capacities["binding_hex"] = word.to_bytes((capacities["policy"]["bits"]+7)//8,"big").hex()
    capacities["template_sha256"] = digest(encoded(template))
    print("Verified",minimum,capacities,flush=True)
    audit = PrefixAudit(rows)
    need(judge.cost(initial)==audit.check(initial)==109,"First run drift")
    prices,postponed = {},{}
    for key,prefix,(skipped,),raw in logs:
        log = list(unpack(raw))
        cost = judge.cost(log)
        need(cost==audit.check(log)==94,"Replay failed")
        need(bool(skipped)==(tuple(sorted(prefix)) in blocked),"Incorrect veto")
        prices.setdefault(key,Counter())[cost] += 1
        postponed.setdefault(key,Counter())[skipped] += 1
    print(prices,postponed,flush=True)
    route = [(None,g) for g in final_groups(list(unpack(logs[0][-1])))]
    gas = {k:grade_readings(route,t) for k,t in (("nominal",False),("stress",True))}
    need(gas==load("gap242.json")["gas"] and seal(logs)==snapshot,"Replay drift")
    src = pins("memory242.py","learn_prior242.py","check_memory242.py","prior_codec242.py",
               "reliable242.py","check_reliable242.py","compass_reliable.py","arrival242.py",
               "check_arrival242.py","trace_order242.py","gap_witness242.json","gap242.json",*SRC)
    result = dict(inputs=src,seal=snapshot,packet=digest(packet),codec=stats,capacity=capacities,
                  first_cost=price(initial),first_digest=digest(encoded(initial)),mask=sorted(mask),
                  mask_rank=mask_rank,mandatory_third=third,protected=counts,blocked=sorted(blocked),
                  lower=restrictions,upper=suffices,minimum=minimum,prices=prices,
                  postponed=postponed,gas=gas,prefixes=len(logs)*a.n)
    save(PACKET,packet,write)
    save("memory242.json",encoded(result),write)


def main():
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    group.add_argument("--propose",nargs=2,type=int,metavar=("FIRST","SECOND"))
    args = parser.parse_args()
    if args.propose:
        i,j = args.propose
        packet = (HERE/PACKET).read_bytes()
        with Archive() as a:
            need(i!=j and 0<=i<a.n and 0<=j<a.n,"Expected distinct IDs")
            request = [i]+[v for v in ring(a.n,j,1) if v!=i]
            order,count = choose_second(request,Planner(decode(a.n,packet)))
            log = run_live(a.n,a.read,fixed(order),True)
        print(encoded(dict(prior_bytes=len(packet),proposed=[i,j],accepted=order[:2],
                           postponed=count,readings=price(log),groups=final_groups(log))).decode())
    else:
        run(args.write)


if __name__=="__main__":
    main()
