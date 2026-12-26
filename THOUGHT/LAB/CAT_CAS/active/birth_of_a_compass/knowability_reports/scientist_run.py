"""Single-trial coordinator and deterministic replay for the Catalytic Scientist.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash scientist.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
import resource
import time
import sys
from pathlib import Path
from random import Random
from itertools import combinations
import json
import math
import shutil

START = time.monotonic()
HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[3] / '_research/gates/compass-counterfactual/085.plan.json'

from scientist_catos import Instruments, digest
import scientist as compass
import scientist_judge as judge
from scientist_judge import require


def dump(path, data):
    with path.open('x', encoding='ascii') as fp:
        json.dump(data, fp, sort_keys=True, separators=(',',':'), allow_nan=False)
        fp.write('\n')


def seal():
    return {p.name:digest(p) for p in (PLAN, HERE/'SCIENTIST_TEST.md',
            HERE/'maple.py', HERE/'kauri.py', HERE/'scientist.py', HERE/'scientist_catos.py',
            HERE/'scientist_judge.py', HERE/'scientist_run.py', HERE/'scientist.sh')}


def metering():
    parent, kids = [resource.getrusage(r) for r in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(seconds=round(time.monotonic()-START,4),
                cpu=round(sum(p.ru_utime+p.ru_stime for p in (parent,kids)),4),
                peak_mib=round(max(parent.ru_maxrss,kids.ru_maxrss)/1024,3))


def certify(run, order, gold):
    mapped = {judge.move(x,order) for x in run['terms']}
    run['exact'] = run['finished'] and mapped == gold
    run['cost'] = len(run['paid']) if run['exact'] else 513
    run['missing'] = sorted(gold - mapped)
    run['spurious'] = sorted(mapped - gold)


def unseen_test(ask, name, rt, run, live, seed):
    # Prefer a hidden joint period with a contrast. Predictions fixed before calling ask.
    rng = Random(seed + 100000)
    old = {x for x,_ in run['paid']}
    bits = [1<<i for i in range(25)]
    tests = live or [a|b for a,b in combinations(bits,2)]
    chosen = None
    for _ in range(100):
        x = rng.getrandbits(25)
        for t in tests:
            b = t & -t
            xs = [x, x^b, x^t^b, x^t]
            if old.intersection(xs):
                continue
            pred = [compass.predict(run['terms'],z) for z in xs]
            if chosen is None:
                chosen = (xs,pred)
            if pred[0] != pred[1] and pred[0] != pred[2]:
                chosen = (xs,pred)
                break
        else:
            continue
        break
    xs,pred = chosen
    issued = [rt.answer(name,z) for z in xs]
    require(issued == pred, 'instrument mismatch')
    observed = [ask(z) for z in xs]
    require(observed == issued, 'failed fresh verification')
    return dict(x=xs,pred=issued,observed=observed)


def panel(rt, seed, index, path, shifts, gold):
    serial = seed + 100*index
    order, challenges = judge.layout(serial)
    ask = judge.oracle(shifts, order)
    name = 'law_' + str(serial)
    run = compass.diagnose(ask, challenges, rt.query)
    rt.save(name, compass.instrument_source(run['terms']))
    rt.reopen()
    sham = compass.diagnose(ask, challenges, lambda p,k,d:rt.query(p,k,d,True))
    noise = int(sham != run)
    for x,_ in run['paid']:
        y = compass.predict(run['terms'],x)
        noise += int(rt.answer(name,x,True) != y or rt.answer(name,x) != y)
    arms = {'learned':run}
    for key,policy in compass.FIXED.items():
        arms[key] = compass.diagnose(ask,challenges,policy)
    arms['quadratic'] = judge.interpolation(ask,order,False)
    arms['minor'] = judge.interpolation(ask,order,True)
    for record in arms.values():
        require(len(record['paid']) <= 512, 'per arm cap')
        for x,y in record['paid']:
            require(compass.predict(gold,judge.move(x,order)) == y, 'oracle vs verifier')
        certify(record,order,gold)
    entry = dict(path=path, seed=serial, order=order, gold=sorted(gold),
                 arms=arms, noise=noise, shifted_determinants=len(shifts))
    if run['exact']:
        periods,live = judge.catalog(run['terms'],order,gold)
        entry.update(periods=periods,joint=live,
                     new_test=unseen_test(ask,name,rt,run,live,serial))
        omit = set(run['terms'])
        if run['edits']:
            omit.symmetric_difference_update([run['edits'][0][1]])
        entry['first_deleted_exact'] = {judge.move(x,order) for x in omit} == gold
        entry['all_deleted_exact'] = not gold
    return entry


def summary(entries):
    require(entries, 'empty challenge set')
    means = {a:sum(row['arms'][a]['cost'] for row in entries)/len(entries)
             for a in entries[0]['arms']}
    valid = all(r['arms']['learned']['exact'] and (not r['gold'] or
                not (r['first_deleted_exact'] or r['all_deleted_exact'])) for r in entries)
    valid &= any(any(t.bit_count() > 1 for t in r['arms']['learned']['terms'])
                 for r in entries)
    valid &= any('new_test' in r for r in entries)
    rival = min((a for a in means if a != 'learned'),key=lambda a:(means[a],a))
    return dict(valid=valid, means=means, best=rival, noise=sum(r['noise'] for r in entries),
                signal=means['half'] - means['learned'])


def gate_pairs(results, costs):
    rows = {}
    for label, archive in results['groups'].items():
        s = summary(archive)
        def arm(key):
            learned = key == 'learned'
            return dict(value=s['means'][key], costs={
                'calls per target':max(len(r['arms'][key]['paid']) for r in archive),
                'source unique probes':len(results['train']['source_queries']) if learned else 0,
                'source policies':len(results['train']['policies']) if learned else 0,
                'peak RSS MiB':costs['peak_mib'], 'wall seconds':costs['seconds']})
        rows[label] = dict(candidate=arm('learned'),baseline=arm(s['best']),
            signal=s['signal'],noise=s['noise'],valid=s['valid'],uncertainty=0)
    return dict(plan_sha256=digest(PLAN),trials=['scientist-085-once'],rows=rows)


def run(work, replay):
    judge.selftest()
    rt = Instruments(work)
    path, shifts = judge.archive(94085)[0]
    order, challenges = judge.layout(94085)
    ask = judge.oracle(shifts,order)
    train = compass.learn(ask,challenges,25)
    rt.save('experiment', compass.program_source(train['program']))
    rt.reopen()
    require(compass.diagnose(ask,challenges,rt.query) == train['source'], 'source replay')
    source = judge.truth(shifts)
    certify(train['source'],order,source)
    results = dict(train=train, source_path=path, source_gold=sorted(source),
                   formalgen=rt.details, groups={}, duplicates={}, seal=seal())
    ledger = dict(plan_sha256=digest(PLAN),trial='scientist-085-once',seal=seal(),
                  program=train['program'],policy_seal=rt.seals['experiment'])
    ledger_path = HERE/'scientist_ledger.json'
    if replay:
        require(json.loads(ledger_path.read_text()) == json.loads(json.dumps(ledger)), 'changed seal')
    else:
        dump(ledger_path, ledger)
    print('Pre-target seal', ledger['program'], digest(ledger_path),flush=True)
    times = {'after_source':metering()}
    seen = {tuple(sorted(source)):path}
    for seed,key in [(95085,'catos-v425-95085'),(96085,'catos-v433-96085')]:
        group = results['groups'][key] = []
        for idx,(path,shifts) in enumerate(judge.archive(seed)):
            gold = judge.truth(shifts)
            tag = tuple(sorted(gold))
            if tag in seen:
                results['duplicates'][path] = seen[tag]
                continue
            seen[tag] = path
            entry = panel(rt,seed,idx,path,shifts,gold)
            group.append(entry)
            dump(work/(str(entry['seed'])+'.json'),entry)
            require(metering()['seconds'] < 600, 'time exhausted')
        times[key] = metering()
        print(key, summary(group),flush=True)
    rt.bank.close()
    results['instruments'] = rt.seals
    require(results['seal'] == seal(), 'source changed')
    dump(work/'scientist_records.json',results)
    records,bank = HERE/'scientist_records.json', HERE/'scientist.holo'
    if replay:
        require(digest(work/'scientist_records.json') == digest(records), 'record drift')
        metrics = json.loads((HERE/'scientist_cost.json').read_text())
        require(gate_pairs(results,metrics['total']) ==
                json.loads((HERE/'scientist_pairs.json').read_text()),'gate drift')
        require(digest(bank) == metrics['bank_sha256'], 'original bank differs')
        rt.path = bank
        rt.reopen()
        for group in results['groups'].values():
            for item in group:
                for x,_ in item['arms']['learned']['paid']:
                    require(rt.answer('law_'+str(item['seed']),x) ==
                            compass.predict(item['arms']['learned']['terms'],x),'bank replay')
        rt.bank.close()
        print('Reproduced records, seals, gate pairs and archived instrument outputs.')
    else:
        require(not records.exists() and not bank.exists(),'immutable payload')
        shutil.copyfile(work/'scientist_records.json',records)
        shutil.copyfile(rt.path,bank)
        times.update(bank_sha256=digest(bank),bank_bytes=bank.stat().st_size,
                     records_sha256=digest(records),total=metering())
        dump(HERE/'scientist_pairs.json',gate_pairs(results,times['total']))
        dump(HERE/'scientist_cost.json',times)
    print(metering())


if __name__ == '__main__':
    require(len(sys.argv) == 3 and sys.argv[1] in ('score','replay'), 'use scientist.sh')
    if sys.argv[1] == 'score':
        require(not (HERE/'scientist_ledger.json').exists(), 'spent trial')
    run(Path(sys.argv[2]), sys.argv[1] == 'replay')
