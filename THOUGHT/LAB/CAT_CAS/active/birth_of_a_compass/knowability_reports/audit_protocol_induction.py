"""Meter the paired endpoints with the new witness induction mechanism.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
import json
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time
from audit_vantage import ROOT,pack,open_record,digest,envelope,transition
from audit_graft import seal
from protocol_induction import acquire,deploy,expand
from recursive_service import Rack,Interface,direct,blind

FAMILIES = [('ring5',482511),('grid7',482712),('layer5',482513)]

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/024.plan.json'
PIN = '721711280fd99fa412ea9ef100e681eacd2cf4325bcebb615619b2674515859b'
CAP = ROOT/'induction_capability.plan.json'
KIND = 'compass.protocol-induction.v1'
ARMS = ('live','rename','deletion','training_cut','erase','shuffle','blind','direct','cold')


def read_plan():
    assert digest(PLAN.read_bytes())==PIN
    assert digest(CAP.read_bytes())=='526d04634c5269d3cd81e3ca0f5e493425872ba6f027f67531852367fe0a0dfd'
    assert digest((ROOT/'PROTOCOL_INDUCTION_TEST.md').read_bytes())==(
        'e93113872635b87c678e346a4ffb44d430124b182e70f57338d358bb8d85eb8b')
    rules = json.loads(CAP.read_bytes())
    slot = open_record((ROOT/'protocol_language.holo').read_bytes(),
                       rules['parent_sha256'],'compass.protocol-language.v1')['slot']
    return json.loads(PLAN.read_bytes()),rules,slot


def train(parent,rules,record):
    racks = [Rack('training',rules['train_seed'],j,parent) for j in range(8)]
    ledger = {}
    for mode in ('live','erase','rename'):
        eyes = [Interface(r,mode) for r in racks]
        op,search = acquire([a.api() for a in eyes])
        ledger[mode] = dict(op=op,search=search,logs=[a.log() for a in eyes])
    child = dict(parent=rules['parent_sha256'],operation=ledger['live']['op'])
    raw = envelope(KIND,child,[transition({},child,'project',0)],
                   'bind restored operands on a new installation')
    ledger['pin'] = digest(raw)
    seal('induction_acquisition.json',pack(ledger),record)
    seal('protocol_induction.holo',raw,record)
    after = open_record((ROOT/'protocol_induction.holo').read_bytes(),ledger['pin'],KIND)
    assert after==child
    return after['operation'],ledger


def trial(kind,seed,j,parent,child,erased,cpu):
    t = process_time()
    device = Rack(kind,seed,j,parent)
    cpu['setup'] += process_time()-t
    entries = {}
    for name in ARMS:
        t = process_time()
        api = Interface(device,name,seed,j)
        metadata = {}
        if name=='direct':
            guess = direct(api)
        elif name=='blind':
            guess = blind(api,seed,j)
        elif name=='cold':
            rule,s = acquire([api.api()])
            metadata.update(tree=rule,programs=len(s['scores']),trace=digest(pack(s)))
            guess = deploy(rule,*api.api())
        elif name=='deletion':
            for i,u,h in entries['live']['p']:
                assert api.read(i,u)==h
            guess = None
            for i in range(4):
                for u in range(8):
                    outcome = api.compare([(1,i,u)])
                    if outcome is not None:
                        guess = outcome
        else:
            guess = deploy(erased if name=='training_cut' else child,*api.api())
        assert guess is None or guess==device.flip
        entries[name] = dict(**api.log(),guess=guess,**metadata)
        cpu[name] += process_time()-t
    return entries


def bill(events,n=0):
    p,q = len(events['p']),len(events['q'])
    return Counter(calls=p+q,raw_letters=6*(p+sum(len(w)-1 for w in events['q'])),
                   members=p*8+q*32,pilots=p,joint=q,per_rack_joint=q,
                   training_candidates=n,tape_failures=0)


def merge(a,b):
    for k,v in b.items():
        if k in ('per_rack_joint','training_candidates'):
            a[k] = max(a[k],v)
        else:
            a[k] += v


def evaluate(plan,rules,train,rows):
    totals = {a:Counter() for a in ARMS}
    count = Counter({a:0 for a in ARMS})
    noise = int(train['rename']!=train['live'])
    for a in ARMS:
        if a not in ('direct','cold'):
            run = train[{'training_cut':'erase','rename':'rename'}.get(a,'live')]
            for log in run['logs']:
                merge(totals[a],bill(log,len(run['search']['scores'])))
    for e in rows:
        noise += e['live']!=e['rename']
        for name,item in e.items():
            count[name] += item['guess'] is not None
            merge(totals[name],bill(item,item.get('programs',0)))
    within = all(z[k]<=cap for z in totals.values() for k,cap in plan['caps'].items())
    limits = rules['per_family']
    checks = dict(complete=count['live']==limits['live_exact'],
                  child=count['deletion']==limits['child_deleted'],
                  training_cut=count['training_cut']==limits['erased_training_only'],
                  erase=count['erase']<=limits['erased_pilots_max'],
                  shuffle=count['shuffle']<=limits['shuffled_pilots_max'],
                  blind=count['blind']<=limits['blind_replanning_max'],
                  relabel=noise==limits['negative_control_discrepancies'],
                  caps=within)
    best = min(('direct','cold'),key=lambda a:(-count[a],totals[a]['calls']))
    def entry(a):
        return dict(value=totals[a]['calls'],costs={k:totals[a][k] for k in plan['caps']})
    row = dict(candidate=entry('live'),baseline=entry(best),signal=count['live']-count['deletion'],
               noise=noise,uncertainty=0,valid=within and count[best]==count['live']==96)
    return dict(counts=count,checks=checks,bills=totals,best=best),row


def run(record):
    assert __debug__
    t = process_time()
    plan,rules,parent = read_plan()
    if record:
        assert not (ROOT/'induction_acquisition.json').exists()
    child,training = train(parent,rules,record)
    cpu = Counter(acquisition=process_time()-t)
    checks = dict(learned=training['live']['search']['best']==rules['required_training_splits'],
                  erasure=training['erase']['search']['best']==rules['required_training_splits_after_erasing_pilot_values'],
                  covers=bool(child) and {i for _,i,h in expand(child)}==set(range(4)))
    strata,prices,ledger = {},{},[]
    for kind,seed in FAMILIES:
        key = kind+'_'+str(seed)
        rows = [trial(kind,seed,j,parent,child,training['erase']['op'],cpu) for j in range(96)]
        strata[key],prices[key] = evaluate(plan,rules,training,rows)
        ledger.extend(pack([key,j,e])+b'\n' for j,e in enumerate(rows))
    passed = all(checks.values()) and all(all(s['checks'].values()) for s in strata.values())
    cap = dict(plan_sha256=digest(CAP.read_bytes()),training=checks,strata=strata,
               capability_pass=passed)
    pairs = dict(plan_sha256=PIN,trials=['single-intervention-census'],rows=prices)
    seal('protocol_induction_stream.jsonl',b''.join(ledger),record)
    seal('induction_capability.result.json',pack(cap),record)
    seal('protocol_induction_pairs.json',pack(pairs),record)
    print('child',child,'acquisition',checks,'capability',passed)
    for key,r in strata.items():
        print(key,r['counts'],r['checks'],r['best'],r['bills']['live']['calls'],
              r['bills'][r['best']]['calls'])
    print(cpu,'CPU',process_time()-t,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
