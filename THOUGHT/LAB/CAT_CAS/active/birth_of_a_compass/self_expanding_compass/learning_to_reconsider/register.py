"""Search for conditionals that change the memory of an unfinished question.

FRAME: bridge
CONSTRUCTION INPUTS: public incidence tables, budgets and inherited instructions
VERIFICATION INPUTS: independent row execution and historical tests outside fitting
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from collections import Counter
from itertools import permutations,product
from archive import check
from compose_probe import Instrument,bits,fuse,leverage
from stop_search import stop

# Empty condition, unconditional extension, ascending response count.
BASE = (0,0,0,0)
FEATURES = ('zero','register','incoming','proposal','register complement',
            'incoming complement','proposal complement','overlap','space per child','buttons used')
ACTIONS = ('append','keep','restart','clear','replace last')
ORDERS = ('ascending','declared','descending','reverse')


def language():
    for order in range(4):
        yield (order,0,0,0)
        for move,(a,b) in product(range(1,5),permutations(range(len(FEATURES)),2)):
            yield (order,move,a,b)


def atoms(q,mask):
    unique = {}
    for j,x in enumerate(q.atoms):
        y = x&mask
        if y and y!=mask:
            unique.setdefault(y,j)
    return list(unique.items())


def choose(items,n,d,prior,program,work,trace=None):
    # Atoms are response masks restricted to the currently possible rows.
    # No query ever contains an index other than a physical input button.
    order,move,a,b = program
    op = prior[3][1]
    check(op==14 and prior[4][:3]==[3,0,2],'Different parent semantics')
    best = None
    def offer(word,hit):
        nonlocal best
        k = hit.bit_count()
        if not 0<k<n:
            return
        work['offers'] += 1
        gain = leverage(prior[0],(n-k,k))
        candidate = ((-gain,max(n-k,k)),int(n-k<k),word,hit)
        if best is None or candidate<best:
            best = candidate
    for hit,j in items:
        offer((j,),hit)
    if not best or n<=2:
        return None if not best else best[2:]
    if order in (0,2):
        ordered = sorted(items,key=lambda p:p[0].bit_count(),reverse=order==2)
    else:
        ordered = items if order==1 else items[::-1]
    word,hit,penultimate = (),0,0
    for extra,j in ordered:
        work['extensions'] += 1
        trial = fuse(op,hit,extra,0)
        proposal = word+(j,)
        offer(proposal,trial)
        act = 0
        if move:
            x,y,z = hit.bit_count(),extra.bit_count(),trial.bit_count()
            values = (0,x,y,z,n-x,n-y,n-z,x+y-z,1<<(d-1),len(word))
            work['comparisons'] += 1
            if values[a]>values[b]:
                act = move
        if trace is not None:
            trace.append([list(word),j,hit.bit_count(),extra.bit_count(),trial.bit_count(),act])
        if act==0:
            word,hit,penultimate = proposal,trial,hit
        elif act==1:
            pass
        elif act==2:
            word,hit,penultimate = (j,),extra,0
        elif act==3:
            word,hit,penultimate = (),0,0
        elif act==4:
            word,hit = word[:-1]+(j,),fuse(op,penultimate,extra,0)
            offer(word,hit)
        else:
            raise ValueError('Bad memory instruction')
        if stop(prior[6],n,hit.bit_count()):
            break
    return best[2:]


def spend(work):
    return sum(work[k] for k in ('columns','offers','extensions','comparisons','states'))


class Exhausted(Exception):
    pass


class Search:
    """An edit can reconsider a node only if its inherited subtree is unresolved."""

    def __init__(self,t,d,prior):
        self.q = Instrument(t,True)
        self.t,self.d,self.prior = t,d,prior
        self.root = (1<<self.q.n)-1
        self.slates = {}

    def actions(self,mask):
        if mask not in self.slates:
            self.slates[mask] = atoms(self.q,mask)
        return self.slates[mask]

    def run(self,edits=(),limit=None,initial=BASE):
        # Decisions and the failure distance of a subtree travel together.
        # A failed child can be retried without forgetting a solved sibling.
        work = Counter()
        book = {}
        def account():
            if limit is not None and spend(work)>limit:
                raise Exhausted
        def visit(mask,r,level):
            n = mask.bit_count()
            if n==1:
                return mask.bit_length()-1,0,0
            if not r:
                return None,mask,0
            key = (mask,r,level)
            if key not in book:
                work['states'] += 1
                account()
                book[key] = evaluate(mask,n,r,level)
            return book[key]
        def branch(mask,r,level,word,hit):
            left,l,x = visit(mask^hit,r-1,level)
            right,h,y = visit(hit,r-1,level)
            if max((mask^hit).bit_count(),hit.bit_count())>1<<(r-1):
                distance = 0
            else:
                distance = 1+min(x if l else r,y if h else r)
            return (word,hit,left,right),l|h,distance
        def evaluate(mask,n,r,level):
            if level:
                old,miss,depth = visit(mask,r,level-1)
                if not miss or n>2**r or old is None:
                    return old,miss,depth
                # First reuse the same cut and give children the newer edit.
                word,hit,_,_ = old
                prev = branch(mask,r,level,word,hit)
                if prev[1]&~miss:
                    return old,miss,depth
                if not prev[1]:
                    return prev
                strategy = edits[level-1]
                if prev[2]>strategy[4]:
                    return prev
                rule = strategy[:4]
            else:
                rule = initial
            work['columns'] += self.q.width
            cand = choose(self.actions(mask),n,r,self.prior,rule,work)
            account()
            if not level:
                return (None,mask,0) if cand is None else branch(mask,r,0,*cand)
            if cand is None or cand[1] in (hit,mask^hit):
                return prev
            size = cand[1].bit_count()
            if max(size,n-size)>1<<(r-1):
                work['refused'] += 1
                return prev
            work['alternatives'] += 1
            proposed = branch(mask,r,level,*cand)
            # Set inclusion is checked on row identities, not on the count.
            if not proposed[1]&~prev[1] and proposed[1]!=prev[1]:
                work['accepted'] += 1
                return proposed
            work['declined'] += 1
            return prev
        try:
            tree,miss,_ = visit(self.root,self.d,len(edits))
        except Exhausted:
            return None,dict(work,units=spend(work))
        return (tree,miss),dict(work,units=spend(work))

    def broken(self,result):
        # Frontier of necessary child-capacity violations. Do not descend
        # into a child already known to exceed its remaining transcript space.
        cuts = []
        def walk(node,m,r):
            if type(node) is not tuple:
                return
            _,hit,l,h = node
            if max(hit.bit_count(),(m^hit).bit_count())>1<<(r-1):
                cuts.append((m,r))
            else:
                walk(l,m^hit,r-1)
                walk(h,hit,r-1)
        walk(result[0],self.root,self.d)
        return cuts


def export(tree):
    if type(tree) is not tuple:
        return tree
    word,hit,left,right = tree
    return [list(word),[[0,export(left)],[1,export(right)]]]


def lost(result):
    return list(bits(result[1]))
