"""Blind replay on every input. Oracle wiring stays in the simulator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_joint.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compile a selective operation from two global rotations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation control, no physical hardware claim
"""
from collections import Counter,defaultdict
from itertools import permutations
from random import Random
from joint import I,align,build,ring,undo

if not __debug__:
    raise SystemExit('Use assertions')


def controls(p):
    # A knows only its ring. B indexes by its private order.
    return {letter:tuple(order[(order.index(i)+step)%8] for i in I)
            for letter,order,step in [('a',I,1),('A',I,-1),('b',p,1),('B',p,-1)]}


def run(moves,w,i):
    for letter in w:
        i = moves[letter][i]
    return i


def calibrate(moves,p):
    def sweep(letter,sensor):
        i = 0
        log = []
        for _ in I:
            log.append(sensor(i))
            i = moves[letter][i]
        assert i==0
        return tuple(log)
    # The B sensor is private to the simulator, only residues are transmitted.
    def b_sensor(i):
        return p.index(i)%4
    av = sweep('b',lambda i:i%4)
    bv = sweep('a',b_sensor)
    trials = []
    def ask(w):
        trials.append(w)
        j = run(moves,w,0)
        assert run(moves,undo(w),j)==0
        return b_sensor(j)
    result = align(av,bv,ask)
    assert len(trials)<=3
    return result,av,bv,trials


def obstruction(moves):
    # Positive moves suffice on a finite cycle. A universal group reaches
    # every ordered k-tuple of distinct positions. One short orbit refutes it.
    expected = 1
    for k in range(1,9):
        expected *= 9-k
        start = I[:k]
        seen = {start}
        q = [start]
        for state in q:
            for g in (moves['a'],moves['b']):
                nxt = tuple(g[x] for x in state)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        if len(seen)<expected:
            if k==4:
                # Post-run test: does each ordered triple force one fourth?
                completion = {t[:3]:t[3] for t in seen}
                assert len(completion)==len(seen)==8*7*6
                for triple,last in completion.items():
                    for motor in moves.values():
                        assert completion[tuple(motor[i] for i in triple)]==motor[last]
            return k,len(seen)
    raise AssertionError('false refusal')


def certify(moves,w,seed):
    assert set(w.lower())=={'a','b'}
    def apply(word):
        return tuple(run(moves,word,i) for i in I)
    assert apply(w)==apply(undo(w))==(1,0,2,3,4,5,6,7)
    kit = []
    for k in range(7):
        v = 'A'*k+w+'a'*k
        swap = list(I)
        swap[k],swap[k+1] = swap[k+1],swap[k]
        assert apply(v)==tuple(swap)
        kit.append(v)
    # Draw the new request only after constructing the reusable kit.
    target = Random(seed).sample(I,8)
    order = list(I)
    steps = []
    for i,wanted in enumerate(target):
        j = order.index(wanted)
        while j>i:
            steps.append(kit[j-1])
            order[j-1],order[j] = order[j],order[j-1]
            j -= 1
    program = ''.join(reversed(steps))
    assert apply(program)==tuple(target)
    return len(program)


def main():
    stats,failures,costs = Counter(),Counter(),Counter()
    groups = [defaultdict(list) for _ in range(3)]
    sizes,macros = [],[]
    example = None
    fourth = None
    joint_witnesses = []
    for seed,t in enumerate(permutations(I[1:])):
        p = (0,)+t
        moves = controls(p)
        learned,av,bv,extra = calibrate(moves,p)
        costs[16+2*sum(map(len,extra))] += 1
        stats['extra',len(extra)] += 1
        # Both observers receive the two exchanged logs and public extra replies.
        # B verifies the proposed macro in its own coordinate system below.
        # Controller owning both, with the same public transcript.
        answers = iter(bv[0] if not x else p.index(run(moves,x,0))%4 for x in extra)
        assert align(av,bv,lambda _:next(answers))==learned
        if learned is None:
            assert all(p[j+4]==p[j]^4 for j in range(4))
            stats['block'] += 1
            word = None
        else:
            assert learned==p
            word,levels = build(ring(learned))
        if word is None:
            missing = obstruction(moves)
            if missing[0]==4 and fourth is None:
                fourth = p
            failures[missing] += 1
        else:
            # B checks by its own indexing. Its private motor is +1;
            # A is expressed through the inferred cross-ring relation.
            back = tuple(learned.index(i) for i in I)
            b_controls = dict(a=ring(back),b=I[1:]+I[:1])
            for name in ('a','b'):
                b_controls[name.upper()] = tuple(b_controls[name].index(i) for i in I)
            for i in I:
                assert run(b_controls,word,back[i])==back[1-i if i<2 else i]
            sizes.append(len(word))
            macros.append(certify(moves,word,960000+seed))
            if example is None or len(word)<len(example[-1]):
                example = p,av,bv,word
        for group,key in zip(groups,(av,bv,(av,bv))):
            group[key].append(bool(word))
        joint_witnesses.append((p,av,bv,bool(word)))
    print('joint verdict resolves two individually mixed views',
          Counter(ok for p,a,b,ok in joint_witnesses if len(set(groups[0][a]))==2 and
                  len(set(groups[1][b]))==2 and len(set(groups[2][a,b]))==1))
    print('fourth witness',fourth)
    print(stats,failures)
    print('success',len(sizes),'swap lengths',min(sizes),max(sizes),
          'new task max',max(macros),'calibration',costs)
    print('short witness',example)
    for g in groups:
        print('class multiplicities',Counter(map(len,g.values())),
              'worlds mixed on feasibility',sum(len(x) for x in g.values() if len(set(x))>1))
    assert sum(failures.values())+len(sizes)==5040


if __name__=='__main__':
    main()
