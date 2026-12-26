"""Single sealed cross-observer experiment, causal controls and record replay.

FRAME: readout
OFF-FRAME: symbol extraction on real static library builds
CARRIER: software_orbit
REPRO: bash linkage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment between observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied graph language, real software readout and no hardware claim
"""
import time
START = time.monotonic()

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import shutil
import sys

import linkage as language
from linkage_build import (Scene, HERE, LAB, PIN, channel, incidents, transmit,
                           check_inputs)
from kinetic_bank import (Bank, check, encode, substrate, fetch, CatOSHoloV5Vault,
                          NONCE, GROUP, fingerprints)

PLAN = LAB/'_research/gates/compass-counterfactual/087.plan.json'
TRIAL = 'linkage-087-once'
TEST = {'xext-x11-99087':(99087,3),'gobject-glib-100087':(100087,6)}
ARMS = ('candidate','cold','shift','original','passive','no_head',
        'expert','forward','global','constant')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open('xb') as fp:
        fp.write(encode(data)+b'\n')


def lock():
    paths = [PLAN,PIN,HERE/'kinetic_bank.py',HERE/'linkage.sh',
             HERE/'linkage.py',HERE/'linkage_build.py',HERE/'linkage_run.py',
             Path(channel.__file__),Path(incidents.__file__)]
    return {'trial':TRIAL,'seal':{str(p.relative_to(LAB)):digest(p) for p in paths}}


def example(batch, tool):
    return [(*scene.input(q),scene.oracle(tool,q)) for scene,q in batch]


def source(scenes,work):
    batch = [(s,q) for s in scenes for q in s.offers(0,4)]
    examples = example(batch,0)
    fit = language.fit(examples)
    check = language.fit(examples,flat_audit=True)
    decoded,packet = transmit(fit['program'],41087)
    sham,_ = transmit(fit['program'],42087)
    seal = dict(decoded=decoded,wire=packet.hex(),frame_noise=int(decoded!=sham))
    write(work/'source.json',seal)
    return dict(fit=fit, uniterated=check, **seal)


def train(source_packet, scene):
    batch = [(scene,q) for q in scene.offers(0,6)]
    data = [example(batch,t) for t in range(2)]
    learned, fits = {},{}
    for name,op in [('candidate',source_packet),('cold',None),
                    ('shift',language.shift(source_packet))]:
        results = [language.fit(rows,op) for rows in data]
        learned[name] = dict(op=op,rules=[r['program'] for r in results])
        fits[name] = results
    learned['original'] = dict(op=None,rules=[source_packet,source_packet])
    return learned, fits, data


def train_features(model, scenes):
    rows, validation = [],[]
    for scene,n in zip(scenes,(6,4)):
        for q in scene.offers(0,n):
            preds = language.forecast(*scene.input(q),model)
            outs = [scene.oracle(t,q) for t in range(2)]
            if n==4:
                validation.append([len(x^y) for x,y in zip(preds,outs)])
            rows.append((language.features(preds,len(scene.defs)), int(outs[0]!=outs[1])))
    return rows,validation


def collect(scene, offers, model):
    return [language.forecast(*scene.input(q),model) for q in offers]


def signatures(outputs):
    return [sha256(encode(sorted(s))).hexdigest() for s in outputs]


def challenge(scene, n, heads, models, work):
    offers = scene.offers(0,n)
    targets = scene.offers(n,n+12)
    choices, predicted, probes = {},{},{}
    for name in ARMS[:-1]:
        if name in ('forward','global','expert'):
            options = [scene.expert(q) for q in offers]
            tests = [scene.expert(q) for q in targets]
        else:
            model = models.get(name, models['candidate'])
            options = collect(scene,offers,model)
            tests = collect(scene,targets,model)
        if name in ('forward','global','original'):
            index = int(name=='global')
            decisions = [index,index]
            choices[name] = dict(streams=decisions)
        else:
            scores = None
            if name in ('candidate','cold','shift'):
                scores = heads[name].predict([language.features(row,len(scene.defs)) for row in options])
            j = 0 if name == 'passive' else language.question(options,scores)
            q = offers[j]
            answers = [scene.oracle(tool,q) for tool in range(2)]
            decisions = [language.choose(options[j],reply) for reply in answers]
            probes[name] = answers[0]!=answers[1]
            choices[name] = dict(offer=q, predicted_gap=len(options[j][0]^options[j][1]),
                                actual_gap=len(answers[0]^answers[1]), scores=scores,
                                gaps=[len(a^b) for a,b in options], streams=decisions)
        predicted[name] = [row[d] for d in decisions for row in tests]
    commitments = {name:signatures(outputs) for name,outputs in predicted.items()}
    write(work/(str(scene.seed)+'.json'),commitments)
    return dict(choices=choices,predictions=commitments,distinguished=probes['candidate'])


def score(scene, n, frozen, prereqs):
    qs = scene.offers(n,n+12)
    gold = [scene.oracle(t,q) for t in range(2) for q in qs]
    stamps = signatures(gold)
    hits = {k:[x==y for x,y in zip(pred,stamps)] for k,pred in frozen['predictions'].items()}
    # Upper bound with label access for features constant by order and tool.
    bound, variation = 0, []
    for t in range(2):
        for order in range(2):
            counts = Counter(stamps[24*t+order:24*t+24:2])
            variation.append(len(counts))
            bound += max(counts.values())
    totals = {k:sum(h) for k,h in hits.items()}
    totals['constant'] = bound
    best = max(ARMS[1:],key=totals.get)
    rescue = [i for i,h in enumerate(hits['candidate']) if h and
              all(not hits[k][i] for k in ('cold','shift','original'))]
    capability = (prereqs and min(variation)>=2 and totals['candidate']>=44
                  and frozen['distinguished'])
    return dict(**frozen,gold=stamps,totals=totals,winner=best,rescue=rescue,
                by_tool={k:[sum(v[:24]),sum(v[24:])] for k,v in hits.items()},
                variation=variation,capability=capability,dependent=capability and len(rescue)>=2)


def accounting(name, result, costs):
    synth = name in ('candidate','cold','shift','passive','no_head')
    wire = synth and name!='cold' or name=='original'
    training = result['fits'].get(name, result['fits']['candidate'])
    jobs = [0]
    if synth:
        jobs.extend(r['examined'] for r in training)
    if wire:
        jobs.append(result['source']['fit']['examined'])
    return {'source links':8*int(wire), 'pair development links':40*int(synth),
            'target calibration links':0 if name in ('forward','global','original','constant') else 2,
            'programs per search':max(jobs),'message bytes':256*int(wire),
            'peak RSS MiB':costs['peak'],'wall seconds':costs['wall']}


def report(result,cost):
    rows = {}
    for label,p in result['panels'].items():
        def entry(name):
            return dict(value=p['totals'][name], costs=accounting(name,result,cost))
        rows[label] = dict(candidate=entry('candidate'),baseline=entry(p['winner']),
                          signal=len(p['rescue']),noise=result['source']['frame_noise'],
                          uncertainty=0,valid=p['capability'])
    return dict(rows=rows,trials=[TRIAL],plan_sha256=digest(PLAN))


def run(mode,work):
    check(mode in ('score','replay'),'mode')
    check_inputs()
    work.mkdir(exist_ok=False)
    ledger, record, cost, gate, stored = [HERE/('linkage'+s) for s in
        ('_ledger.json','_records.json','_cost.json','_gate.json','.holo')]
    if mode=='score':
        check(not any(p.exists() for p in (ledger,record,cost,gate,stored)),'trial taken')
        write(ledger,lock())
    check(json.loads(ledger.read_bytes())==lock(),'source changed')
    receipt = substrate()
    bank = Bank(work/'linkage.holo')
    scenes = {s:Scene(work,s,4) for s in (95087,96087)}
    src = source(list(scenes.values()),work)
    print('Sender sealed.',flush=True)
    scenes[97087] = Scene(work,97087,6)
    models, fits, raw_train = train(src['decoded'], scenes[97087])
    write(work/'models.json',models)
    scenes[98087] = Scene(work,98087,4)
    observations, validation = train_features(models['candidate'],[scenes[97087],scenes[98087]])
    bank.fit(observations)
    # Removing the sender also removes any information in the fitted readout.
    heads = {'candidate':bank}
    for arm in ('cold','shift'):
        heads[arm] = Bank(work/(arm+'.holo'))
        rows,_ = train_features(models[arm],[scenes[97087],scenes[98087]])
        heads[arm].fit(rows)
    item = dict(teacher=src['wire'],models=models,receipt=receipt)
    saved,stamp = bank.seal('linkage',item)
    check(saved==json.loads(encode(item)),'reloaded programs')
    trained = saved['models']['candidate']
    used = any(k==-1 for p in trained['rules'] for k,_ in p[0])
    revised = any(world.evaluate(root,src['decoded'])!=ans
                  for rows in raw_train for world,root,ans in rows)
    prereqs = (used and revised and src['fit']['errors'][0]==0
               and src['uniterated']['errors'][0]>0 and not any(map(any,validation))
               and all(x['errors'][0]==0 for x in fits['candidate']))
    frozen = {}
    for label,(seed,n) in TEST.items():
        scenes[seed] = Scene(work,seed,n+12)
        frozen[label] = challenge(scenes[seed],n,heads,saved['models'],work)
    print('Both panels committed before scoring.',flush=True)
    panels = {k:score(scenes[s],n,frozen[k],prereqs) for k,(s,n) in TEST.items()}
    # Is a grammar barrier merely a search depth barrier? No role in scoring.
    exhaustive = [language.fit(rows,limit=None) for rows in raw_train]
    result = dict(panels=panels, source=src, fits=fits, validation=validation,
                  models=models, advisors={k:v.stats for k,v in heads.items()}, substrate=receipt, seal=stamp,
                  ungated_flat=exhaustive, used=used, revised=revised,
                  observations={str(s):v.record() for s,v in scenes.items()})
    write(work/'linkage_records.json',result)
    if mode=='score':
        with stored.open('xb') as dest, bank.path.open('rb') as f:
            shutil.copyfileobj(f,dest)
        write(record,result)
    check(record.read_bytes()==(work/'linkage_records.json').read_bytes(),'record replay mismatch')
    check(fetch(stored,'linkage')==saved,'original slot mismatch')
    CatOSHoloV5Vault(stored,GROUP,NONCE).cold_mount_into(bank.model)
    check(fingerprints(bank.model)==bank.stats['weights'],'model drift')
    stats = [resource.getrusage(r) for r in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    usage = dict(wall=round(time.monotonic()-START,4),
                 cpu=round(sum(r.ru_utime+r.ru_stime for r in stats),4),
                 peak=round(max(r.ru_maxrss for r in stats)/1024,3),
                 bank_bytes=stored.stat().st_size,
                 links=sum(len(s.cache) for s in scenes.values()),
                 nm_calls=sum(len(s.files)+len(s.cache) for s in scenes.values()),
                 objects_bytes=sum(p.stat().st_size for p in work.glob('*.o')))
    if mode=='score':
        write(cost,usage)
        write(gate,report(result,usage))
    check(json.loads(gate.read_bytes())==report(result,json.loads(cost.read_bytes())),'registry')
    print(mode,usage,'source',src['fit']['program'],'validated',prereqs)
    for k,p in panels.items():
        print(k,p['totals'],len(p['rescue']),p['capability'],p['choices']['candidate']['offer'])


if __name__ == '__main__':
    run(sys.argv[1],Path(sys.argv[2]))
