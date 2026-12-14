"""Blind by construction to the identity of the next row. No parameter writes.

FRAME: readout
OFF-FRAME: all targets and exact comparisons are evaluated outside the learned process
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from collections import Counter
from random import Random
from sys import argv
from archive import check,ident,load,emit,source
from transfer_banks import PIN,transfer
from row_checker import simulate,novel,exact
from cold import reader,READERS,DEV
from register import Search,export,lost,language
from probe_history import load as previous_load
from stop_search import scan
from path_cost import Model,confirm
from deploy_menu import build
from revise import device

PREVIOUS = '29abadefc921ba640a9bd0ed999da482dd02a2c5f5b454bf3a883924736e4f66'


def plans(edits,order,seed):
    candidates = list(language())
    rnd = Random(seed)
    return dict(sixth=[],seventh=edits[:1],eighth=edits,last_alone=edits[1:],
                reversed=edits[::-1],order_only=order,
                no_memory=[(v[0],0,0,0,v[4]) for v in edits],
                no_ancestor=[(*v[:4],0) for v in edits],
                ascending_keep=[[0,1,3,8,255]],
                random=[(*rnd.choice(candidates),v[4]) for v in edits])


def score(s,edits,order,seed):
    # Same maximum work and number of paid observations per arm.
    ceiling = 16*(s.q.n-1)*(s.q.width+1)
    results = {}
    old = scan(s.t,s.d,s.prior,s.prior[6])
    test = None
    unresolved = {}
    for name,codes in plans(edits,order,seed).items():
        answer,meter = s.run(codes,limit=ceiling)
        if answer is None:
            results[name] = dict(exhausted=True,missing=s.q.n,work=meter['units'])
            continue
        tree = export(answer[0])
        missing = lost(answer)
        info = simulate(s.t,s.d,tree,missing)
        if name=='sixth':
            check(info['tree']==ident(old['tree']) and info['groups']==sorted(old['open']),'Base mismatch')
        if name in ('sixth','seventh','eighth'):
            unresolved[name] = set(missing)
        if name=='eighth':
            info['new_splits'] = novel(s.t,tree)
            if not missing:
                # Reinvoke the earlier price rule for a fixed public profile.
                model = Model(s.t,[s.q.n-1]+[1]*(s.q.n-1),s.d,s.prior,tree)
                op = model.choose(s.prior[5])
                bills,key = confirm(model,op)
                info['price'] = [model.old,model.old+op['change'],max(bills),key]
            test = tree
        info.update(work=meter['units'],exhausted=False)
        if name!='eighth':
            info.pop('groups')
        results[name] = info
    check('sixth' in unresolved,'Insufficient base allowance')
    if len(unresolved)==3:
        check(unresolved['eighth']<=unresolved['seventh']<=unresolved['sixth'],'Regressed')
    return results,ceiling,test


def rollup(rows):
    totals = {}
    for name in rows[0]['results']:
        cells = [r['results'][name] for r in rows]
        totals[name] = dict(solved=sum(c['missing']==0 for c in cells),lost=sum(c['missing'] for c in cells),
                            exhausted=sum(c['exhausted'] for c in cells),work=sum(c['work'] for c in cells))
    return totals


def prior_cases(prior,edits):
    # Only now read the earlier evidence. Historical data never train a proposal.
    old = previous_load('test6.holo',PREVIOUS)
    entries = []
    for family,rows in old['records'].items():
        for x in rows:
            if 'groups' not in x:
                continue
            t = [[0]*x['n'] for _ in x['columns']]
            for j,col in enumerate(x['columns']):
                for i in col:
                    t[j][i] = 1
            check(ident([t,x['d']])==x['bank'],'Other historical bank')
            s = Search(t,x['d'],prior)
            reports,_,_ = score(s,edits,[],x['index'])
            check(reports['sixth']['tree']==x['price']['learned']['id'],'Different raw plan')
            old_plan = build(t,True,x['d'],prior,'revised')
            check(ident(old_plan['plan'])==x['price'][x['previous']]['id'],'Different deployed plan')
            check(sorted(old_plan['unresolved'])==sorted(x['groups']),'Incorrect older groups')
            rows_before = set(sum(x['groups'],[]))
            accepted = reports['eighth']
            eligible = not accepted['exhausted'] and set(sum(accepted['groups'],[]))<=rows_before
            entries.append(dict(bank=x['bank'],raw=reports['sixth']['missing'],before=len(rows_before),
                                seven=reports['seventh']['missing'],after=accepted['missing'] if eligible
                                else len(rows_before),edit=accepted,eligible=eligible))
    return entries


def audit(mode):
    _,programs = reader()
    prior,edits = programs[:7],programs[7:]
    # Only the order-only control and the integrity checks use the fit record.
    dev = load('development.holo',DEV)
    order = dev['ordering']['edits']
    check(edits==dev['main']['edits'],'Neural readout')
    train = {ident(device(621570+i)) for i in range(96)}
    for j in range(1,5):
        train.update(ident(device(930000+1000*j+i)) for i in range(64))
    groups = {}
    for row,(label,n,i,t,d) in enumerate(transfer()):
        key = ident([t,d])
        check(key not in train,'Repeated fit case')
        s = Search(t,d,prior)
        results,cap,tree = score(s,edits,order,749891+row)
        case = dict(size=n,case=i,pin=key,d=d,cap=cap,results=results)
        if label=='small':
            ref = exact(t,d)
            check(ref['feasible'] or all(z['missing'] for z in results.values()),'Impossible success')
            case['exact'] = ref
        if label=='conjugation':
            check(all(z['missing']==n for z in results.values()),'Leaked orientation')
        if results['eighth']['missing']:
            case.update(remaining=tree,columns=[[j for j,b in enumerate(col) if b] for col in t])
        groups.setdefault(label,[]).append(case)
        if i==0:
            print(label,n,'losses',*[results[k]['missing'] for k in ('sixth','seventh','eighth')],
                  flush=True)
    summary = {name:rollup(cases) for name,cases in groups.items()}
    summary['all'] = rollup(sum(groups.values(),[]))
    print('fresh',summary['all'],flush=True)
    historical = prior_cases(prior,edits)
    print('prior',len(historical),[sum(c[k] for c in historical) for k in ('before','raw','seven','after')],
          flush=True)
    emit('transfer.holo',mode,dict(reader=READERS[8],prior=PREVIOUS,control=order,geometry=PIN,
         fresh=groups,summary=summary,historical=historical,
         sources=source('score.py','transfer_banks.py','row_checker.py','cold.py','register.py','archive.py',
                        'TRANSFER.md')))


if __name__=='__main__':
    audit(argv[1])
