"""Read a proposed certificate with the independent signed group implementation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory
"""
from collections import defaultdict
from itertools import combinations
from sys import argv
from evidence import check,ident,take,seal,source
from four_link import tasks
from suite_v4 import build_b4_group,b4_conj
from verify_suite_v4 import evaluate_policy

BOOK = 'e28018f7a61c689c5895fcd38f6f94bb5ee04af3381171caff0429c98098dfe4'


def check_tables(data):
    frames = list(map(tuple,data['frames']))
    check(sorted(frames)==build_b4_group(),'Incomplete signed group')
    n = len(frames)
    yes = sum(1<<i for i,f in enumerate(frames) if f[0]*f[1]>0)
    no = ((1<<n)-1)^yes
    sets = [sum(1<<i for i in c) for c in data['cells']]
    lookup = {s:j for j,s in enumerate(sets)}
    check(len(lookup)==len(sets) and all(tuple(c)==tuple(i for i in range(n) if s>>i&1)
          for c,s in zip(data['cells'],sets,strict=True)),'Malformed subsets')
    # Directly enumerate all possible public histories using the case
    # owner's group product. Columns map each reply to its possible frames.
    columns = []
    history = {}
    balanced = []
    against = []
    for j,p in enumerate(frames):
        groups = defaultdict(int)
        reverse = [0]*n
        for k,f in enumerate(frames):
            groups[b4_conj(p,f)] |= 1<<k
        for r,values in groups.items():
            h = lookup[values]
            history[p,r] = h
            for k in data['cells'][h]:
                reverse[k] = values & (no if yes>>k&1 else yes)
        against.append(reverse)
        columns.append(dict(groups))
        if all((yes&v).bit_count()==(no&v).bit_count() for v in groups.values()):
            balanced.append(j)
    check(set(history.values())==set(range(len(sets))) and len(history)==data['first'] and
          balanced==data['balanced'],'Missing public case')
    central = [q for q in columns if len(q)==1]
    check(len(central)>=2,'Missing padding probes')
    # Allowed second probes for one particular first reply. For each
    # allowed probe accumulate frames requiring the opposite answer.
    local = []
    for h,cell in enumerate(data['cells']):
        mask = 0
        for j,column in enumerate(against):
            if not any(sets[h]&column[f] for f in cell):
                mask |= 1<<j
        local.append(mask)
    wins = {}
    for column in columns:
        available = (1<<n)-1
        for s in column.values():
            available &= local[lookup[s]]
        for s in column.values():
            check(wins.setdefault(lookup[s],available)==available,'Not well defined')
    conflicts = []
    for h,cell in enumerate(data['cells']):
        bad = 0
        for j,column in enumerate(against):
            if wins[h]>>j&1:
                for f in cell:
                    bad |= column[f]
        conflicts.append(bad)
    return frames,sets,history,columns,yes,no,local,wins,conflicts


def certify(data,name,objects):
    frames,sets,history,columns,yes,no,local,wins,conflicts = objects
    allowed = ({frames[j] for j in data['balanced']} if name=='balanced' else set(frames))
    domain = {h for (p,r),h in history.items() if p in allowed}
    lower = data['scopes'][name]['lower']
    upper = data['scopes'][name]['upper']
    check(len(lower)==len(set(lower)) and set(lower)<=domain,'Fake packing')
    # For each direction there must be a globally winning option for i
    # that cannot be decoded on the union. For probes winning on i, a
    # collision must lie within j or involve opposite votes across i,j.
    def witness(i,j):
        return (wins[i]&~local[j]) or (conflicts[i]&sets[j])
    checks = 0
    for a,b in combinations(lower,2):
        check(witness(a,b) and witness(b,a),'Unproven separation')
        checks += 1
    check(sorted(x for group in upper for x in group)==sorted(domain),'Wrong cover')
    assignment = {}
    decoder = []
    size = 0
    for code,group in enumerate(upper):
        worlds = 0
        w = wins[group[0]]
        for h in group:
            check(wins[h]==w,'No common routing table')
            assignment[h] = code
            worlds |= sets[h]
        # A winning observation must always give a single possible vote on
        # the whole class, regardless of which first action emitted the code.
        for j,column in enumerate(columns):
            if w>>j&1:
                for block in column.values():
                    possible = block&worlds
                    check(not (possible&yes and possible&no),'Ambiguous final vote')
                    size += int(bool(possible))
        decoder.append((w,worlds))
    bits = (len(upper)-1).bit_length()
    check(1<<(bits-1)<len(lower)<=len(upper)<=1<<bits,'Bit gap')
    encoder = {key:assignment[v] for key,v in history.items() if key[0] in allowed}
    receipt = dict(probes=len(allowed),histories=len(encoder),cells=len(domain),
                   packing=len(lower),classes=len(upper),pairs=checks,entries=size,bits=bits,
                   masks=len({w for w,_ in decoder}),decoding=ident(decoder))
    return receipt,encoder,decoder


def choose(message,menu,static):
    frames,columns,yes,no,decoder = static
    mask,worlds = decoder[message]
    return next((j for j,probe in enumerate(menu) if mask>>frames.index(tuple(probe))&1),None)


def recover(message,probe,reading,static):
    frames,columns,yes,no,decoder = static
    _,worlds = decoder[message]
    possible = worlds & columns[frames.index(tuple(probe))][tuple(reading)]
    check(possible and not (possible&yes and possible&no),'Unknown vote')
    return int(bool(possible&yes))


def replay(objects,encoder,decoder):
    frames,_,_,columns,yes,no,*_ = objects
    static = (frames,columns,yes,no,decoder)
    items = [task for task in tasks() if task.public_view()['family'].startswith('b4_')]
    def policy(view,session):
        message = encoder[tuple(view['stage1_probe']),tuple(view['stage1_reply'])]
        menu = view['stage2_menu']
        j = choose(message,menu,static)
        if j is None:
            session.abstain()
        else:
            bit = recover(message,menu[j],session.query_menu(j),static)
            session.submit_certificate(bit)
    return evaluate_policy(items,policy,'joint')


def run(mode):
    data = take('joint_codes.holo',BOOK)
    objects = check_tables(data)
    rows = {}
    for name in ('all','balanced'):
        receipt,encoder,decoder = certify(data,name,objects)
        print(name,receipt,flush=True)
        receipt['post_score'] = replay(objects,encoder,decoder)
        print(receipt['post_score'],flush=True)
        rows[name] = receipt
    seal('joint_check.holo',mode,dict(book=BOOK,rows=rows,code=source('check_codes.py')))


if __name__=='__main__':
    run(argv[1])
