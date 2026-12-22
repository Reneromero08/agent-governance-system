"""A certificate and a constructive adversarial replay on the fixed Jacquard record.

FRAME: readout
OFF-FRAME: arbitrary current permutation with fixed calibration history
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_salvage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate calibration programs from failures of reuse
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter,defaultdict
import sys
from time import monotonic,process_time
from audit_jacquard import ROOT,pack,digest,open_record,seal,routes,exclusions,extract,KIND
from climb_proof import extract_locked_skeleton,certify_lean_source,verify_repair_preserves_lock
from jacquard import compatible,components
from verify_jacquard import from_scratch
from salvage import synthesize,examiner,reverse_order_example


def formal():
    src = (ROOT/'Salvage.lean').read_text()
    locked,key = extract_locked_skeleton(src)
    assert key=='51e75106bf78f2e57ff3f1e42bfc26073cc03c8901e71c0e06987d05581ca1fc'
    bad = src.replace('label a = label b','label a = label a')
    assert bad!=src and not verify_repair_preserves_lock(locked,bad)[0]
    r = certify_lean_source(src,original_locked_source=locked)
    assert r.passed and r.status=='lean_kernel_verified'
    assert r.compiler_output.count("'Salvage.")==4
    print(r.status,r.compiler_output,flush=True)
    return dict(lock=key,source=r.certificate_sha256)


def independent(tx,rx,h,rules):
    # Build the quotient by collecting all possible sender assignments
    # at each receiver, merging every pair that can reach the same site.
    root = {x:x for x in h}
    for r in rules:
        sources = defaultdict(set)
        for x,w in zip(h,tx):
            sources[w&r].add(x)
        for i,y in enumerate(rx):
            together = sources[y&r]
            assert together
            # Use the receiver itself as an additional union node.
            k = -i-1
            root.setdefault(k,k)
            merge = {root[x] for x in together}|{root[k]}
            if len(merge)>1:
                name = max(merge)
                root = {a:name if b in merge else b for a,b in root.items()}
    canonical = {}
    for x in sorted(set(h)):
        canonical.setdefault(root[x],x)
    return {x:canonical[root[x]] for x in h}


def rival(h,route,word,label):
    first = {}
    for i,index in enumerate(route):
        x = h[index]
        key = word[x]
        j = first.setdefault(key,i)
        y = h[route[j]]
        if label[x]!=label[y]:
            alt = route[:]
            alt[i],alt[j] = alt[j],alt[i]
            assert sorted(alt)==list(range(len(h)))
            assert [word[h[a]] for a in route]==[word[h[a]] for a in alt]
            assert label[h[alt[i]]]!=label[h[route[i]]]
            return [j,i,y,x]
    return None


def repair(h,route,labels,words,chosen):
    names = sorted(labels)
    buckets = defaultdict(set)
    direct = {}
    for x in names:
        key = words[x]
        buckets[key].add(labels[x])
        direct.setdefault(key,{})
        direct[key].setdefault(labels[x],len(direct[key]))
    sizes = [len(s) for s in buckets.values()]
    optimum = (max(sizes)-1).bit_length()
    probes,errors = synthesize(names,examiner(names,words,labels))
    assert len(probes)==optimum
    # Independent decoding by component and direct encoding equality.
    code = {x:sum(int(x in mask)<<i for i,mask in enumerate(probes)) for x in names}
    assert all(code[x]==direct[words[x]][labels[x]] for x in names)
    decode = {(words[x],code[x]):labels[x] for x in names}
    assert len(decode)==len(set(labels.values()))
    assert all(labels[h[a]]==decode[words[h[a]],code[h[a]]] for a in route)
    delivered = [0]*len(h)
    for j,mask in enumerate(probes):
        sent = [int(x in mask) for x in h]
        received = [sent[a] for a in route]
        delivered = [v+(b<<j) for v,b in zip(delivered,received)]
    assert [decode[words[h[a]],v] for a,v in zip(route,delivered)]==[labels[h[a]] for a in route]
    knockouts = []
    for bit in range(optimum):
        remaining = {x:(words[x],code[x]&~(1<<bit)) for x in names}
        bad = rival(h,route,remaining,labels)
        assert bad is not None
        knockouts.append(bad)
    selected = rival(h,route,words,chosen)
    assert bool(selected)==any(len({chosen[x] for x in names if words[x]==v})>1 for v in buckets)
    assert rival(h,route,{x:(words[x],chosen[x]) for x in names},chosen) is None
    return dict(old=len(decode),fresh=len(sizes),bins=sizes,bits=optimum,
                calls=len(errors)+1,trace_sha=digest(pack(errors)),
                commands=probes,swaps=knockouts,selected=selected),errors


def replay(bits,path,logs):
    h,z = bits,[0]*256
    tx,rx = [0]*256,[0]*256
    prior,commands = [0],[]
    cases,example = [],None
    for j,event in enumerate(logs):
        t,u = divmod(j,3)
        route = path[t]
        mask = set(event['mask'])
        hist = Counter(zip(h,z))
        assert sorted([a,b,n] for (a,b),n in hist.items())==event['hist']
        if u==2:
            matches,_ = compatible(hist,commands,t,u,prior)
            candidates,rules = from_scratch(tx,rx,t,u)
            assert sorted(matches)==event['options']==candidates
            prior = [s|(1<<t) for s in matches]
            labels,_ = components(sorted(set(h)),matches)
            assert labels==independent(tx,rx,h,rules)
            assert len(set(labels.values()))==event['width']
            words = {x:2*int(x in commands[-2])+int(x in commands[-1]) for x in labels}
            assert [words[h[a]] for a in route]==[w%4 for w in z]
            chosen = {x:int(x in mask) for x in labels}
            row,errors = repair(h,route,labels,words,chosen)
            cases.append(row)
            if row['selected'] and example is None:
                example = dict(round=t+1,failures=errors)
        sent = [int(x in mask) for x in h]
        received = [sent[a] for a in route]
        if u==2:
            pred = {(a,b):v for a,b,v in event['forecast']}
            assert received==[pred[k] for k in zip(h,z)]
            h = [2*x+y for x,y in zip(h,received)]
        else:
            z = [2*x+y for x,y in zip(z,received)]
        commands.append(mask)
        tx = [a+(b<<j) for a,b in zip(tx,sent)]
        rx = [a+(b<<j) for a,b in zip(rx,received)]
    assert len(cases)==8
    return cases,example


def classify(records,trials):
    # Post hoc description of the emitted masks only. It does not exclude
    # alternative encodings of the same library at the same cost.
    counts = Counter()
    for j,item in enumerate(records):
        idx,t = divmod(j,8)
        log = trials[idx]['logs']['live']
        support = {x for x,z,n in log[3*t+2]['hist']}
        for probe in item['commands']:
            ones = set(probe)
            forms = [f for f in range(2<<t)
                     if len({(x in ones)^((x&f).bit_count()%2) for x in support})==1]
            if not forms:
                counts['nonlinear'] += 1
            elif any(f.bit_count()<=1 for f in forms):
                counts['bit'] += 1
            else:
                counts['xor'] += 1
    print('observed masks',counts,flush=True)


def main(mode):
    assert mode in ('record','check') and __debug__
    start = monotonic()
    assert digest((ROOT/'SALVAGE_TEST.md').read_bytes())=='9c12ce2d87b8123db8485b1f8bbef9bec3c377f1ba34c24da93f189d9aebe64b'
    results = dict(formal=formal(),order=reverse_order_example())
    packet = open_record((ROOT/'jacquard.holo').read_bytes(),
                 'dc9efdaef46c6d32372075de08272a846f268aee425e7acfe66b10e1b8375a74',KIND)
    prev = open_record((ROOT/'twill.holo').read_bytes(),
        '41b364e7eaffa5b4a7aca2c743b3f1a1194de0a9312fbfcf1006fc8e92e20ce9','compass.twill.v1')
    seen = exclusions()
    seen.update(r['file']['sha'] for k in ('twill-code','twill-images') for r in prev[k])
    for k,f in [('jacquard-source',0),('jacquard-optics',2)]:
        records = []
        trace = None
        for i,((meta,bits),trial) in enumerate(zip(extract(f,seen),packet[k],strict=True)):
            assert trial['file']==meta
            cases,ex = replay(bits,routes(i),trial['logs']['live'])
            if trace is None and ex:
                trace = dict(file=i,**ex)
            records.extend(cases)
        counts = Counter(c['bits'] for c in records)
        print(k,counts,'lost bits',sum(c['old']-c['fresh'] for c in records),
              'calls',sum(c['calls'] for c in records),'chosen',sum(bool(c['selected']) for c in records),
              'extra',sum(c['bits'] for c in records),'example',trace,flush=True)
        results[k] = dict(records=records,example=trace)
    seal('salvage_receipt.json',pack(results)+b'\n',mode=='record')
    for k in ('jacquard-source','jacquard-optics'):
        classify(results[k]['records'],packet[k])
    print('wall',monotonic()-start,'CPU',process_time(),flush=True)


if __name__=='__main__':
    main(sys.argv[1])
