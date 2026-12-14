"""Keep the reconstruction independent of the case owners' scores and control books.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from itertools import combinations
import sys
from evidence import ROOT,check,ident,digest,seal,source
from transfer_book import evaluate,synthetic
import group_transfer as gt
import rank_families as rank
from merge_cold import IDS,reopen

V5 = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v5'
PINS = {
    'suite_v5.py':'eec721c04c37bb59e334db6376965b7da1f60db04c3d495b7f35543acc515015',
    'verify_suite_v5.py':'033ebd7c9b86df779a339dbf281a6b681dc0202d4973874463db197cfed10fa8',
}
PUBLIC = '724ccf3d300e4592fa6a4df1ad08f4512af2c9a2fa9fedc74fe776460ebf1dd2'


def associations(reader):
    tests = {}
    for condition in ('nominal','stress'):
        items,cases,n = rank.panel(condition=='stress')
        vertices,events = zip(*items,strict=True)
        report = evaluate(events,reader,True)
        edges = []
        for i,j in combinations(range(len(items)),2):
            if any(a[5]==b[5] and a[3]!=b[3] for a in events[i] for b in events[j]):
                edges.append((vertices[i],vertices[j]))
        check(len(edges)==report['edges'],'Conflict count')
        tests[condition] = dict(vertices=vertices,families=events,edges=edges,cases=cases,n=n,
                                evaluation=report)
        print(condition,len(vertices),len(edges),len(cases),{k:(s['messages'],s['failed'])
              for k,s in report['results'].items()},flush=True)
    # Only after first-fit and exact control assignments are determined.
    external = rank.load('colour238.json')['stats']
    for name,row in tests.items():
        cell = external[name]
        expected = {(tuple(a),tuple(b)) for a,b,_ in cell['edges']}
        check(set(row['edges'])==expected and
              set(row['cases'])==set(cell['repaired']+cell['unresolved']),'Owner differs')
    # Freeze the nominal sender on the second bank. No new vertex
    # gets an invented code. The independent stress fit is separate.
    ref = tests['nominal']
    lookup = {ref['vertices'][i]:m for m,g in enumerate(ref['evaluation']['learned']) for i in g}
    row = tests['stress']
    row['unseen'] = [x for x in row['vertices'] if x not in lookup]
    row['collisions'] = [(a,b) for a,b in row['edges'] if a in lookup and b in lookup
                         and lookup[a]==lookup[b]]
    print('nominal on stress',len(row['unseen']),len(row['collisions']),flush=True)
    return tests


def group_games(reader):
    compiled = gt.compile_pairs(reader[-1])
    for name,pin in PINS.items():
        check(digest((V5/name).read_bytes())==pin,'Different owner')
    sys.path.insert(0,str(V5))
    import suite_v5 as sv
    records = {}
    stats = []
    for fam,votes,rows,resolves in historical_domains(sv):
        scope = 'balanced' if fam=='b4_balanced_joint' else 'all'
        law = gt.response_law(votes,rows)
        enc,groups,counts = gt.construct(votes,rows,law,compiled,scope)
        counts['verified'] = gt.verify(votes,rows,enc,groups,scope,resolves)
        records[fam] = (enc,groups,votes,rows)
        stats.append([fam,counts])
        print(fam,counts,flush=True)
    callbacks = gt.callbacks(records)
    import verify_suite_v5 as owner
    cases = sv._generate_full_records()
    public = [{k:v for k,v in t.items() if k!='secret'} for t in cases]
    check(ident(public)==PUBLIC,'Public historical suite changed')
    score = owner.evaluate_two_stage_policy('reconstructed',*callbacks,cases)
    check(score==owner.evaluate_two_stage_policy('reconstructed',*callbacks,cases[::-1])
          and score['tape_mutated']==score['tape_restored']=='40/40','Owner tape or state error')
    print('external',score,flush=True)
    for n in (12,20,24,28,32,40,64,128):
        v,x = gt.dihedral(n)
        enc,g,counts = gt.construct(v,x,gt.response_law(v,x),compiled,'all')
        counts['verified'] = gt.verify(v,x,enc,g,'all')
        stats.append([n,counts])
        print('fresh',n,counts['distinct'],counts['messages'],counts['verified'],flush=True)
    return dict(control=score,rows=stats,owner=PINS,public=PUBLIC,
                relation=sorted(compiled.items()))


def historical_domains(sv):
    _,_,votes,rows,_,_,resolves = sv._b4_history_info()
    yield 'b4_balanced_joint',votes,rows,resolves
    yield 'b4_general_joint',votes,rows,resolves
    _,_,votes,rows,resolves = sv._d16_history_info()
    yield 'd16_transcript_blind',votes,rows,resolves


def main(mode):
    _,reader = reopen(19)
    check(len(reader)==20,'Incomplete handoff')
    runs = {}
    for n in (12,32,64,128):
        runs[n] = [evaluate(synthetic(n,i),reader,n==12) for i in range(3)]
        print(n,[[x['messages'] for x in r['results'].values()] for r in runs[n]],flush=True)
    picard = associations(reader)
    group = group_games(reader)
    seal('merge_transfer.holo',mode,dict(reader=IDS[19],policies=ident(reader),
         anonymous=sorted(runs.items()),picard=picard,groups=group,catalog=rank.PINS,
         code=source('transfer_memory.py','group_transfer.py','transfer_book.py',
                     'rank_families.py','MEMORY_TRANSFER.md')))


if __name__=='__main__':
    main(sys.argv[1])
