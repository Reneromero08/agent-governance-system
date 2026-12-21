"""One training search. Seal a syntax-only handoff before opening holdouts.

FRAME: readout
OFF-FRAME: identifying anonymous dispatcher configurations by opaque response equality
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_language.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing transferable instruments across noncommuting protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic software services, no hardware claim
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from resource import RUSAGE_SELF,getrusage
import sys
from time import process_time
from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from protocol_language import synthesize,match
from protocol_service import (ARMS,FAMILIES,Channel,setup,choices,reduced,
                              training,training_reader,reader)

KIND = 'compass.protocol-language.v1'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/022.plan.json'
PIN = 'c9c0bad9af4232f3045d9cbda105dc9f01f857cddb067da4b3ba69a9e114c49a'
PREFIX = 'protocol_language'


def train(record):
    devices = list(map(Channel,training()))
    read,log = training_reader(devices,False)
    slot,missing,attempts = synthesize(3,read)
    read2,log2 = training_reader(devices,True)
    swapped = synthesize(3,read2)
    noise = int((slot,missing,attempts)!=swapped or log!=log2)
    obj = dict(slot=slot)
    packet = envelope(KIND,obj,[transition({},obj,'project',0)],
                      'load an anonymous observation instruction')
    receipt = dict(pin=digest(packet),legacy_gaps=missing,queries=log,attempts=attempts,
                   noise=noise,calls=len(log)*64,input_bytes=sum(len(w)*64 for w,_ in log),
                   max_word_bytes=max(len(w) for w,_ in log))
    seal(PREFIX+'_discovery.json',pack(receipt),record)
    seal(PREFIX+'.holo',packet,record)
    restored = open_record((ROOT/(PREFIX+'.holo')).read_bytes(),receipt['pin'],KIND)
    assert restored==obj
    return restored,receipt


def run_rack(kind,seed,m,j,installed,words,cpu):
    t = process_time()
    pairs,ref,blind,bindings = setup(kind,seed,m,j)
    channels = list(map(Channel,pairs))
    rivals = choices(seed,j,words)
    job = dict(index=j,ref=ref,blind=blind,bindings=bindings,arms={})
    cpu['setup'] += process_time()-t
    for arm in ARMS:
        t = process_time()
        state = installed.copy() if arm in ('live','deletion','rename') else {}
        if arm=='deletion':
            del state['slot']
        read,log = reader(channels,ref,blind,arm=='rename')
        claims = match(m,bindings,read,state.get('slot'),rivals.get(arm))
        if arm=='rename':
            claims = [15-i if i is not None else None for i in claims]
        cpu[arm] += process_time()-t
        # Compress repeated L0 records. All are checked before factoring.
        legacy = [events[:m*m] for events in log]
        if arm=='live':
            job['legacy'] = legacy
        assert legacy==job['legacy']
        job['arms'][arm] = dict(extra=[events[m*m:] for events in log],answers=claims)
    return job


def costs(training_bill):
    return {k:training_bill.get(k,0) for k in
            ['calls','input_bytes','max_word_bytes','expanded_columns_per_channel','tape_failures']}


def summarize(rows,train):
    counts = Counter({a:0 for a in ARMS})
    bills = {a:costs(train if a in ('live','deletion','rename') else {}) for a in ARMS}
    noise = train['noise']
    valid = train['legacy_gaps']==32 and len(train['attempts'])==1456
    for row in rows:
        arms = row['arms']
        noise += int(arms['live']!=arms['rename'])
        valid &= arms['deletion']==arms['legacy']
        valid &= all(mask==0 for block in row['legacy'] for _,mask in block)
        for a,r in arms.items():
            answers = r['answers']
            valid &= all(h is None or row['ref'][h]==x for h,x in zip(answers,row['blind'],strict=True))
            counts[a] += int(None not in answers)
            bill = bills[a]
            for base,extra in zip(row['legacy'],r['extra'],strict=True):
                bill['expanded_columns_per_channel'] = max(
                    bill['expanded_columns_per_channel'],len(extra))
                bill['calls'] += 32*(len(base)+len(extra))
                lengths = [len(w) for w,mask in base+extra]
                bill['input_bytes'] += 32*sum(lengths)
                bill['max_word_bytes'] = max(bill['max_word_bytes'],max(lengths))
    caps = json.loads(PLAN.read_bytes())['caps']
    valid &= all(b[k]<=v for b in bills.values() for k,v in caps.items())
    valid &= counts['live']==len(rows)==96 and counts['deletion']==counts['legacy']==0
    best = max(ARMS[2:-1],key=lambda a:counts[a])
    score = dict(candidate=dict(value=counts['live'],costs=bills['live']),
                 baseline=dict(value=counts[best],costs=bills[best]),
                 signal=counts['live']-counts['deletion'],noise=noise,
                 valid=valid,uncertainty=0)
    return score,dict(best=best,counts=counts,bills=bills)


def run(record):
    assert __debug__ and sha256(PLAN.read_bytes()).hexdigest()==PIN
    assert digest((ROOT/'PROTOCOL_LANGUAGE_TEST.md').read_bytes())==(
        '658f080e97d56a493fb4eb2e8bf7fed4e416ee25530efd84b8cdc77e958dc94e')
    if record:
        assert not (ROOT/(PREFIX+'_discovery.json')).exists()
    cpu = Counter()
    t0 = process_time()
    installed,receipt = train(record)
    cpu['training_and_control'] = process_time()-t0
    words = list(reduced())
    scores,summary,ledger = {},{},[]
    for kind,seed,m in FAMILIES:
        key = kind+'_'+str(seed)
        rows = [run_rack(kind,seed,m,j,installed,words,cpu) for j in range(96)]
        scores[key],summary[key] = summarize(rows,receipt)
        ledger.extend(pack(dict(family=key,**r))+b'\n' for r in rows)
    evidence = dict(plan_sha256=PIN,trials=['single-grammar-census'],rows=scores)
    seal(PREFIX+'_stream.jsonl',b''.join(ledger),record)
    seal(PREFIX+'_bills.json',pack(summary),record)
    seal(PREFIX+'_pairs.json',pack(evidence),record)
    print('installed',installed,'CPU',cpu,'total',process_time()-t0,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)
    for key,s in summary.items():
        print(key,s['counts'],scores[key])


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
