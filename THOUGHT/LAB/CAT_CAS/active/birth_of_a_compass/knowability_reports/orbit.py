"""Find a composable observation and plan experiments on its induced states.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_orbit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing experiment composition and a law for its readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible stacks with opaque scalar meters, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations,product

from splice import Span,Inconsistent
from weave import emit


class Stop(Exception):
    pass


def recipe_program(code,base,a,items):
    kind,slot,tokens = code
    if kind=='register':
        return emit(tokens,items[:slot]+(a,)+items[slot:])
    first = ((a,),(items[0],))
    w = tuple(first[i^slot][0] for i in base)
    for old,fresh in zip(items,items[1:]):
        env = w,(fresh,),(old,),(a,)
        w = tuple(v for t in tokens for v in env[t])
    return w


def generate(library,extended):
    if not extended:
        for candidate in library.candidates:
            for slot in range(3):
                yield 'register',slot,candidate
    else:
        for length in range(2,4):
            for tokens in product(range(4),repeat=length):
                if 0 in tokens and 1 in tokens:
                    for slot in range(2):
                        yield 'operand',slot,tokens


def apply(model,x):
    a,b,c = model
    return (a+b*x)/(1-c*x)


def matches(model,path):
    try:
        return all(apply(model,x)==y for x,y in zip(path,path[1:]))
    except ZeroDivisionError:
        return False


def identify(path,trace):
    # Each model must make a prediction on at least one unused transition.
    for width in (1,2,3):
        s = Span()
        try:
            for x,y in zip(path[:width],path[1:]):
                if width==1:
                    s.add((1,),(y-x,))
                else:
                    s.add((1,x,x*y)[:width],(y,))
        except Inconsistent:
            continue
        if len(s.rows)!=width:
            continue
        data = tuple(s.rows[i][-1] for i in range(width))
        model = data+(1,0) if width==1 else data+(0,) if width==2 else data
        if matches(model,path):
            trace['width'] = width
            return model
        trace['bad_models'].append(model)
    raise Stop('no predictive response law')


class Investigator:
    def __init__(self,library,promotion=True,revise=True):
        self.library = library
        self.promotion = promotion
        self.revise = revise
        self.rule = None
        self.models = []
        self.planner = Planner()
        self.active = None

    def try_rule(self,code,a,items,read,neutral,values):
        transitions = {}
        for x,y in permutations(items,2):
            w = recipe_program(code,self.library.base,a,(x,y))
            if len(w)>5:
                return ('budget',w)
            out = read(w)
            u,v = values[x],values[y]
            if u==neutral or v==neutral:
                predicted = v if u==neutral else u
                if out!=predicted:
                    return ('identity',w,out,predicted)
            if (u,v) in transitions and transitions[u,v]!=out:
                return ('alias',w,out,transitions[u,v])
            if any(t==out and i!=u and j==v for (i,j),t in transitions.items()):
                return ('not cancellable',w,out)
            transitions[u,v] = out
        return None

    def calibrate(self,a,items,read,trace):
        self.active = None
        neutral = read((a,))
        values = {x:read(tuple((a,x)[i] for i in self.library.base)) for x in items}
        others = tuple(x for x in items if values[x]!=neutral)
        if len(set(values.values()))!=2 or len(others)<4:
            raise Stop('insufficient contrast')
        trace.update(reject=[],bad_models=[],prior_rules=len(self.models))
        if self.rule is not None:
            reason = self.try_rule(self.rule,a,items,read,neutral,values)
            if reason:
                trace['reject'].append((self.rule,reason))
                self.rule = None
        if self.rule is None:
            for grammar in (False,True):
                if grammar and not self.promotion:
                    break
                survivors = []
                for code in generate(self.library,grammar):
                    reason = self.try_rule(code,a,items,read,neutral,values)
                    if reason:
                        trace['reject'].append((code,reason))
                    else:
                        survivors.append(code)
                if survivors:
                    trace['survivors'] = survivors
                    self.rule = survivors[0]
                    break
            if self.rule is None:
                raise Stop('program space exhausted')
        trace['rule'] = self.rule
        path = [neutral]
        for size in range(1,5):
            w = recipe_program(self.rule,self.library.base,a,others[:size])
            if len(w)>2*size+1:
                raise Stop('program too long')
            path.append(read(w))
        trace['path'] = path
        if len(set(path))!=len(path):
            raise Stop('colliding powers')
        for i,model in enumerate(self.models):
            if matches(model,path):
                trace['reuse'] = i
                self.active = model
                break
            trace['bad_models'].append(model)
        if self.active is None:
            if self.models and not self.revise:
                raise Stop('fixed chart incompatible')
            self.active = identify(path,trace)
            self.models.append(self.active)
        trace['model'] = self.active
        self.start = neutral

    def recover(self,n,read,work):
        if self.active is None:
            raise Stop('uncalibrated')
        orbit = [self.start]
        for _ in range(n-1):
            try:
                x = apply(self.active,orbit[-1])
            except ZeroDivisionError as exc:
                raise Stop('pole') from exc
            if x in orbit:
                raise Stop('state alias')
            orbit.append(x)
        decode = {x:i for i,x in enumerate(orbit)}
        self.planner.extend(n-1)
        answer = [None]*n
        todo = list(range(n))
        while todo:
            a = todo[0]
            def test(part):
                w = recipe_program(self.rule,self.library.base,a,tuple(part))
                h = read(w)
                if h not in decode or decode[h]>len(part):
                    raise Stop('unreachable reading')
                work['programs'] += 1
                work['largest'] = max(work['largest'],len(part))
                return decode[h]
            answer[a] = a
            for x in self.planner.resolve(todo[1:],None,test,work):
                answer[x] = a
            todo = [v for v in todo if answer[v] is None]
        return tuple(answer)


class Planner:
    """Exact uniform-assignment dynamic program on distinct successor powers.

    State indices name iterations of the learned transition. Concatenating
    i transitions and j transitions acts like i+j on the same path.
    Costs are unnormalized sums over possible assignments.
    """
    def __init__(self):
        self.reach = [{0:1}]
        self.known = [{0:(0,0,0)}]
        self.open = [(0,0,0)]
        self.work = Counter()

    def extend(self,limit):
        while len(self.reach)<=limit:
            n = len(self.reach)
            ways = Counter()
            for v,k in self.reach[-1].items():
                for step in (0,1):
                    ways[v+step] += k
            self.reach.append(ways)
            best = {v:(0,0,0) for v,k in ways.items() if k==1}
            for i in range(1,n):
                j = n-i
                totals = {v:[count,count*(2*i+1)] for v,count in ways.items()}
                for u,l in self.reach[i].items():
                    x,y,_ = self.known[i][u]
                    for v,r in self.reach[j].items():
                        self.work['products'] += 1
                        a,b,_ = self.known[j][v]
                        totals[u+v][0] += r*x+l*a
                        totals[u+v][1] += r*y+l*b
                for s,(x,y) in totals.items():
                    if s not in best or (x,y,i)<best[s]:
                        best[s] = x,y,i
            self.known.append(best)
            choices = []
            for i in range(1,n+1):
                left = self.known[i].values()
                r,p,_ = self.open[n-i]
                choices.append(((1<<n)+(sum(x for x,_,_ in left)<<(n-i))+(r<<i),
                                ((2*i+1)<<n)+(sum(y for _,y,_ in left)<<(n-i))+(p<<i),i))
            self.open.append(min(choices))

    def resolve(self,items,state,test,work):
        n = len(items)
        if not n:
            return []
        work['calls'] += 1
        if state is None:
            size = self.open[n][2]
        else:
            size = self.known[n][state][2]
            if not size:
                work['forced'] += n
                return items if state else []
        obs = test(items[:size])
        rest = None if state is None else state-obs
        if rest is not None and rest not in self.reach[n-size]:
            raise Stop('incompatible children')
        return (self.resolve(items[:size],obs,test,work)
                + self.resolve(items[size:],rest,test,work))
