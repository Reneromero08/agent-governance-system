"""One sealed trial and replay with separate capability, cost and attribution.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import shutil
import sys
import time

START = time.monotonic()
HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[3]/'_research/gates/compass-counterfactual/086.plan.json'
import kinetic as learner
import kinetic_judge as judge
from kinetic_bank import Bank, check, encode, fetch, fingerprints, substrate, CatOSHoloV5Vault, NONCE, GROUP

TRIAL = 'kinetic-086-once'
FIXED = ('first', 'positive', 'graph')
SIZES = {5:97086, 6:98086}


def write(path, data):
    with path.open('xb') as f:
        f.write(encode(data)+b'\n')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lock():
    paths = [PLAN, HERE/'KINETIC_TEST.md', HERE/'scientist_judge.py',
             HERE/'kinetic.sh', *sorted(HERE.glob('kinetic*.py'))]
    return {'trial':TRIAL, 'seal':{p.name:digest(p) for p in paths}}


def prepare(m, seed, det, bank, receipt):
    order = judge.mapping(m*m, seed)
    arms, details = {}, {}
    for name in ('candidate', *FIXED):
        meter = judge.Budget(m, order, det)
        sensor, paid = meter.port()
        labels, history, valid = learner.explore(m*m, sensor, seed, name,
                                      bank if name == 'candidate' else None)
        program = learner.compile_plan(m*m, labels, 'graph' if name == 'graph' else 'lift')
        details[name] = dict(history=history, calibration=meter.used,
                             replies_sha=sha256(encode(sorted(paid.items()))).hexdigest(),
                             challenge_pass=valid, classes=len(program),
                             class_counts=dict(Counter(g[0].bit_count() for g in program)))
        if name == 'candidate':
            item = dict(program=program, labels=sorted(labels.items()), substrate=receipt)
            saved, stamp = bank.seal('width'+str(m*m), item)
            program = saved['program']
            details[name].update(seal=stamp,
                                 invalid_identities=judge.identities(labels, order, m))
            arms['remove'] = learner.compile_plan(m*m, labels, 'remove')
            other = judge.mapping(m*m, seed+2000)
            arms['rewire'] = [[judge.move(x, other) for x in group] for group in program]
        arms[name] = program
    return order, details, arms


def measure(order, m, det, program, tasks, info):
    meter = judge.Budget(m, order, det)
    meter.used = meter.det_calls = info['calibration']
    observations = []
    if info['challenge_pass']:
        for name, shifts, gold in tasks:
            ask, paid = meter.port(shifts)
            try:
                terms = learner.execute(program, ask)
            except OverflowError:
                break
            failures = {judge.move(t,order) for t in terms} ^ gold
            copied = sorted(t for t in terms if t.bit_count() >= 3 and t not in paid
                            and judge.move(t,order) in gold)
            example = None
            if copied:
                v = copied[0]
                family = next(g for g in program if v in g)
                example = [family[0],v]
            observations.append(dict(key=name, correct=not failures, errors=len(failures),
                                    queries=len(paid), terms=len(terms), copied=len(copied),
                                    example=example, answers=sorted(paid.items()),
                                    output_sha=sha256(encode(sorted(terms))).hexdigest()))
    exact = bool(tasks) and len(observations) == len(tasks) and all(t['correct'] for t in observations)
    return dict(exact=exact, score=meter.used if exact else 120001, paid=meter.used,
                det_calls=meter.det_calls, rounds=len(info['history']),
                calibration=info['calibration'], cases=observations)


def compare(m, prepared, det):
    order, details, arms = prepared
    tasks, excluded = judge.panel(m)
    scores = {name:measure(order,m,det,program,tasks,details.get(name,details['candidate']))
              for name,program in arms.items()}
    winner = min(FIXED,key=lambda a:scores[a]['score'])
    c = scores['candidate']
    saved = scores['remove']['score']-c['score']
    gain = scores[winner]['score']-c['score']
    neural = scores['first']['score']-c['score']
    broken = sum(h['broken'] for h in details['candidate']['history'])
    capability = (len(tasks) >= 2 and c['exact'] and not details['candidate']['invalid_identities']
                  and broken > 0 and any(t['copied'] for t in c['cases'])
                  and any(not t['correct'] for t in scores['rewire']['cases']) and saved >= 100)
    return dict(arms=scores, excluded=excluded, calibration=details, winner=winner, saved=saved,
                gain=gain, neural=neural, broken=broken, capability=capability,
                distinct=len(tasks), competitive=capability and scores[winner]['exact'] and gain>=100)


def report(records, cost):
    rows = {}
    for m,seed in SIZES.items():
        p = records['panels'][str(m)]
        def row(arm):
            s = p['arms'][arm]
            return dict(value=s['score'],costs={'paid per panel':s['paid'],
                        'background rounds':s['rounds'],'wall seconds':cost['wall'],
                        'peak RSS MiB':cost['peak']})
        rows['catos-m%d-%d'%(m,seed)] = dict(candidate=row('candidate'),
            baseline=row(p['winner']), uncertainty=0, signal=max(0,p['saved']), noise=0,
            valid=p['capability'] and p['arms'][p['winner']]['exact'])
    return dict(rows=rows, trials=[TRIAL], plan_sha256=digest(PLAN))


def costs(path):
    stats = [resource.getrusage(r) for r in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,4), peak=round(max(
        s.ru_maxrss for s in stats)/1024,3), cpu=round(sum(s.ru_utime+s.ru_stime for s in stats),4),
        bytes=path.stat().st_size, archive_bytes=sum((judge.ROOT/(n+'_results.json')).stat().st_size
                                    for _,n,_,_,_ in judge.SOURCES))


def run(mode, work):
    check(mode in ('score','replay'), 'unknown mode')
    work.mkdir(exist_ok=False)
    ledger = HERE/'kinetic_ledger.json'
    bankfile = HERE/'kinetic.holo'
    records = HERE/'kinetic_records.json'
    gate = HERE/'kinetic_gate.json'
    cost = HERE/'kinetic_cost.json'
    if mode == 'score':
        check(not any(p.exists() for p in (ledger, bankfile, records, gate, cost)), 'trial taken')
        write(ledger,lock())
    check(json.loads(ledger.read_bytes()) == lock(), 'sealed source mismatch')
    receipt = substrate()
    det = judge.reference()
    bank = Bank(work/'kinetic.holo')
    programs = {m:prepare(m,seed,det,bank,receipt) for m,seed in SIZES.items()}
    # Both banks sealed before loading a single task.
    panels = {str(m):compare(m,programs[m],det) for m in SIZES}
    result = dict(panels=panels, advisor=bank.stats, substrate=receipt)
    write(work/'kinetic_records.json',result)
    if mode == 'score':
        with bankfile.open('xb') as out, bank.path.open('rb') as src:
            shutil.copyfileobj(src,out)
        write(records,result)
    check(records.read_bytes() == (work/'kinetic_records.json').read_bytes(), 'trace mismatch')
    for m in SIZES:
        slot = 'width'+str(m*m)
        check(fetch(bankfile,slot) == fetch(bank.path,slot), 'stored program differs')
    CatOSHoloV5Vault(bankfile,GROUP,NONCE).cold_mount_into(bank.model)
    check(fingerprints(bank.model) == bank.stats['weights'], 'weights differ')
    usage = costs(bank.path)
    if mode == 'score':
        write(cost,usage)
        write(gate,report(result,usage))
    check(report(result,json.loads(cost.read_bytes())) == json.loads(gate.read_bytes()), 'gate mismatch')
    print(mode, usage, {k:v for k,v in bank.stats.items() if k not in ('weights','observed')})
    for m,p in panels.items():
        print(m, {k:v for k,v in p.items() if k not in ('arms','calibration')})
        for k,r in p['arms'].items():
            print(k, r['rounds'],r['calibration'],r['paid'],sum(t['correct'] for t in r['cases']),
                  sum(t['copied'] for t in r['cases']))


if __name__ == '__main__':
    run(sys.argv[1],Path(sys.argv[2]))
