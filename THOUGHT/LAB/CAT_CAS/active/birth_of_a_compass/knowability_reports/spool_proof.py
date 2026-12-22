"""Exact post hoc checks on the sealed programs, without further acquisition.

FRAME: readout
OFF-FRAME: exact reconstruction from anonymous counts of linked events
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B spool_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct new sensors from disagreement about possible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software count oracle with a growing observation window
"""
from collections import Counter
from itertools import product
from audit_spool import ROOT, open_record, digest, KIND, json, MODES
from verify_spool import counts, read
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def projection(prior, columns):
    # Resolve exactly the specified junctions. Keep every other junction as
    # a hub. Existence is equivalent to balanced connected Euler support.
    choices = []
    for w in columns:
        a,b,c = prior['0'+w],prior[w+'0'],prior['1'+w]
        choices.append([(x,a-x,b-x,c-b+x) for x in range(max(0,b-c),min(a,b)+1)])
    words = list(prior)
    hubs = set(columns)
    base = []
    for v in words:
        if v[:-1] not in hubs:
            base.append((v,v[:-1]))
        if v[1:] not in hubs:
            base.append((v,v[1:]))
    for cells in product(*choices):
        d = {}
        def rep(x):
            while x in d:
                x = d[x]
            return x
        def link(x,y):
            p,q = rep(x),rep(y)
            if p!=q:
                d[q] = p
        for x,y in base:
            link(x,y)
        for w,c in zip(columns,cells):
            for i,size in enumerate(c):
                if size:
                    link(str(i//2)+w, w+str(i%2))
        if len({rep(x) for x in words})==1:
            yield dict(zip(columns,cells))


def value(choice,mask):
    return sum(choice[t[1:-1]][2*int(t[0])+int(t[-1])] for t in mask)


def determined(data):
    f = {}
    for key,y in data:
        if f.setdefault(key,y)!=y:
            return False
    return True


def decision(prior,live,rivals,baselines):
    h = len(live[0])
    if h==1:
        assert all(mask==live for mask in baselines.values())
        return True,list(baselines),'same'
    # Every possible one-word substitute must separate the prospective pair.
    a,b = [counts(s,h) for s in rivals]
    potential = {t[1:-1] for t in a.keys()|b.keys() if a[t]!=b[t]}
    target = {t[1:-1] for t in live}
    one = False
    for w in sorted(potential):
        options = projection(prior,sorted(target|{w}))
        if determined((c[w][0],value(c,live)) for c in options):
            one = True
            break
    same = []
    for mode,mask in baselines.items():
        cols = sorted(target | {t[1:-1] for t in mask})
        vals = {(value(c,mask),value(c,live)) for c in projection(prior,cols)}
        assert len({y for _,y in vals})>1
        if determined(vals):
            same.append(mode)
        if mode=='entropy':
            reverse = determined((b,a) for a,b in vals)
            relation = ('same' if reverse else 'entropy_finer') if mode in same else (
                'live_finer' if reverse else 'incomparable')
    return one,same,relation


def first(log):
    out = {}
    for mask,rivals,answer in log:
        out.setdefault(len(mask[0]),(mask,rivals,answer))
    return out


def main():
    packet = (ROOT/'spool.holo').read_bytes()
    assert digest(packet)=='87dd3929f03819b06c813a547edbf5b217cf74d445c6379d2127d88e92919818'
    book = (ROOT/'spool_ledger.json').read_bytes()
    assert digest(book)=='6f245f7834814fc5676a6462aab5c12802bee92b5a7674a4029dbb581d356580'
    panels = open_record(packet,digest(packet),KIND)
    for panel,rows in json.loads(book).items():
        totals,derived = Counter(),Counter()
        chains = []
        for i,scores in enumerate(rows):
            arms = panels[panel][i]['results']
            queries = {m:first(arms[m]['log']) for m in MODES}
            seq = arms['live']['output']
            run = {}
            for h,(live,rivals,reply) in queries['live'].items():
                controls = {m:queries[m][h][0] for m in MODES[1:]}
                simple,same,relation = decision(counts(seq,h-1),live,rivals,controls)
                assert read(counts(seq,h),live)==reply
                info = scores['live']['levels'][str(h)]
                prev = run.get(h-1,(0,0,0)) if info['parents'] else (0,0,0)
                run[h] = tuple(a+1 if b else 0 for a,b in zip(prev,(True,not simple,not same)))
                totals.update(dict(tests=1,single=int(simple),multi=int(not simple),
                                   new=int(not same)))
                totals[relation] += 1
                derived.update(same)
            chains.append(tuple(max(col) for col in zip(*run.values())))
            assert chains[-1][0]==scores['live']['depth']
        print(panel,totals,derived,chains,flush=True)
    source = (ROOT/'Spool.lean').read_text()
    skeleton,pin = extract_locked_skeleton(source)
    assert pin=='e227419ccb5618053fb637a1a2def9e921021a7d46fdcd61bbb760a4a1bde647'
    mutation = source.replace('k < m','k <= m')
    assert mutation!=source and not verify_repair_preserves_lock(skeleton,mutation)[0]
    result = certify_lean_source(source,original_locked_source=skeleton)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Spool.")==5 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    main()
