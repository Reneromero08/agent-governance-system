"""Check the original suite and a distinct, charged interface after sealing the policy.

FRAME: readout
OFF-FRAME: a separate scorer sees outcomes after the public planner has picked a set
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an affordable question and certify it despite missing calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent finite calibration tasks plus a separate experimenter-supplied masking model
"""
from collections import Counter, defaultdict
from itertools import product, combinations
from pathlib import Path
from random import Random
import sys

from seal import HERE, avoid_labels, check, digest, ident, save, seal, suite
from plan import candidate_set, next_move, translate
import verify_suite as reference

PICKS = 'f4574a9d78e5ec1f40dfea7302ecde4450d4b34bc4387572f97a35a29e38eff2'
REF = 'f825668c341010d2d3ce2bad5a39c265c29d7a5a9a3181318ecc1b34f6c3997b'
POLICIES = ('candidate','row','column')


def replay(tasks,groups):
    cursor = iter(groups)
    def dispatch(pub,rng):
        return [pub['probes'][i] for i in next(cursor)]
    score = suite.evaluate_policy(tasks,dispatch)
    check(next(cursor,None) is None,'Extra choices')
    return score


def fixed_shape(tasks):
    # Extra retrospective control. Allow a different index set for each
    # family, budget and menu length. No conditioning on probe responses.
    buckets = defaultdict(list)
    for i,t in enumerate(tasks):
        buckets[t['family'],t['budget'],len(t['probes'])].append(i)
    groups = [None]*len(tasks)
    for (_,k,n),positions in buckets.items():
        def objective(group):
            return sum(replay([tasks[i]],[group])['solvable_certified']=='1/1' for i in positions)
        best = max(combinations(range(n),k),key=objective)
        for i in positions:
            groups[i] = best
    return replay(tasks,groups)


def compare(tasks,chosen):
    check(digest((HERE/'picks.holo').read_bytes())==PICKS and
          digest(Path(reference.__file__).read_bytes())==REF and __debug__,'Unsealed or assertions off')
    x = reference.policy_exact_public_planner
    suite_results = dict(compass=replay(tasks,chosen),
                         fixed=reference.best_fixed_subset_by_family(tasks),
                         shape=fixed_shape(tasks),
                         exact=suite.evaluate_policy(tasks,x,seed=101),
                         controls=reference.verify_forged_controls(tasks))
    suite_results.update(picks=sum(map(len,chosen)),cap=sum(t['budget'] for t in tasks),
                         exact_picks=sum(len(x(suite.public_view(t),None)) for t in tasks))
    return suite_results


def encode(pub,rng):
    rows,target,tol = translate(pub)
    n,d = len(rows),len(target)
    if tol is None and d>1:
        # Coordinates are t (the triple parity) and five free bits.
        p = target.index(1)
        cols = [[int(i==p) for i in range(n)]]
        for j in range(n):
            if j!=p:
                cols.append([int(i==j)^(target[j]*int(i==p)) for i in range(n)])
        for _ in range(5*d):
            j = rng.randrange(1,d)
            k = rng.choice([a for a in range(d) if a!=j])
            cols[k] = [x^y for x,y in zip(cols[k],cols[j],strict=True)]
        rows = [list(r) for r in zip(*cols,strict=True)]
        states = set()
        for x in product(range(2),repeat=d):
            y = tuple(sum(i*j for i,j in zip(r,x,strict=True))%2 for r in rows)
            check(sum(i*j for i,j in zip(y,target,strict=True))%2==x[0],'Bad re-encoding')
            states.add(y)
        check(len(states)==2**n,'Degenerate change')
    order = list(range(n))
    rng.shuffle(order)
    return [rows[i] for i in order],order,tol


def audit_partial():
    # For each of 3^6 partial matrices compare possible / necessary
    # single and pair XOR repairs against all full binary completions.
    count = checks = 0
    for prefix in product((None,0,1),repeat=6):
        table = [prefix[i:i+2] for i in range(0,6,2)]
        predicted = dict(candidate_set(table,2,None))
        truth = []
        for tail in product(range(2),repeat=prefix.count(None)):
            tail = iter(tail)
            flat = [next(tail) if x is None else x for x in prefix]
            rows = [2*a+b for a,b in zip(flat[::2],flat[1::2],strict=True)]
            singles = {(i,) for i,x in enumerate(rows) if x==2}
            pairs = {(i,j) for i,j in combinations(range(3),2) if rows[i]^rows[j]==2}
            truth.append(singles|pairs)
        check(set(predicted)==set.union(*truth) and
              {k for k,v in predicted.items() if not v}==set.intersection(*truth),
              'Bad completion family')
        count += 1
        checks += len(truth)
    return dict(partial=count,completions=checks)


def column_control(rows,b,tol):
    if len(rows[0])==1 or not list(candidate_set(rows,b,tol)):
        return False
    # Hide one nuisance column. If a solution exists, filling this
    # column with zero still permits it. A copy of the signal kills it.
    partial = [r[:-1]+[None] for r in rows]
    left = [r[:-1]+[0] for r in rows]
    right = [r[:-1]+[r[0]] for r in rows]
    check(list(candidate_set(left,b,tol)) and not list(candidate_set(right,b,tol)),
          'Missing opposite completions')
    for method in POLICIES:
        check(next_move(partial,b,tol,method)[0]=='buy','Premature release')
    return True


def acquire(matrix,order,b,tol,method):
    n,d = len(matrix),len(matrix[0])
    seen = [[None]*d for _ in range(n)]
    steps = []
    while True:
        status,pick,left = next_move(seen,b,tol,method)
        if status!='buy':
            break
        i,j = pick
        check(seen[i][j] is None and len(steps)<n*d,'Illegal purchase')
        seen[i][j] = matrix[i][j]
        steps.append([i,j,str(seen[i][j]),left])
    check(status in ('release','refuse') and
          all(None not in seen[i] for i in pick),'Missing information')
    return [order[i] for i in pick],steps,status


def masked(tasks,public_truth):
    totals = {method:Counter() for method in POLICIES}
    by_task = [{p:0 for p in POLICIES} for t in tasks]
    data,example = [],{}
    cap = controls = 0
    for trial in range(32):
        rng = Random(731914+trial)
        batch = {p:[] for p in POLICIES}
        for index,t in enumerate(tasks):
            pub = avoid_labels(suite.public_view(t))
            matrix,order,tol = encode(pub,rng)
            full = len(matrix)*len(matrix[0])
            cap += full
            controls += int(column_control(matrix,pub['budget'],tol))
            for p in POLICIES:
                pick,steps,status = acquire(matrix,order,pub['budget'],tol,p)
                check(bool(pick)==bool(public_truth[index]),'Class disagrees with public optimum')
                batch[p].append(pick)
                c = totals[p]
                count = len(steps)
                c['bought'] += count
                c['probes'] += len(pick)
                c[status] += 1
                c['half_'+(status if 2*count<=full else 'undecided')] += 1
                by_task[index][p] += count
                data.append([index,trial,p,pick,status,ident(steps)])
                if trial==0 and p=='candidate':
                    # Preserve the unresolved half-price family for replay.
                    mid = [[None]*len(matrix[0]) for _ in matrix]
                    for i,j,_,_ in steps[:full//2]:
                        mid[i][j] = matrix[i][j]
                    example[str(index)] = dict(trace=steps,pick=pick,order=order,cap=full,
                        viable=[list(k) for k,_ in candidate_set(mid,pub['budget'],tol)])
        for p in POLICIES:
            report = replay(tasks,batch[p])
            c = totals[p]
            c['correct'] += int(report['solvable_certified'].split('/')[0])
            c['controls'] += int(report['impossible_abstained'].split('/')[0])
            c['false'] += report['false_certificates']
            check(report['catalytic_restorations']=='24/24','Damaged loan')
    return dict(cap=cap,totals={p:dict(c) for p,c in totals.items()},by_task=by_task,
                example=example,opposite=controls,replay_hash=ident(data))


def main(mode):
    planned = [r['picks'] for r in seal('check')]
    tasks = suite.build_all_tasks()
    official = compare(tasks,planned)
    print('Public',[(k,v['solvable_certified']) for k,v in official.items()
                    if isinstance(v,dict) and 'solvable_certified' in v],official['picks'])
    audit = audit_partial()
    hidden = masked(tasks,planned)
    print('Masked',hidden['cap'],hidden['totals'],hidden['opposite'],audit)
    data = dict(official=official,audit=audit,masked=hidden,seal=PICKS,reference=REF,
                verifier=digest((HERE/'run.py').read_bytes()))
    save(mode,data,"scores.holo","compass.hidden_calibration.v1")


if __name__=="__main__":
    main(*sys.argv[1:])
