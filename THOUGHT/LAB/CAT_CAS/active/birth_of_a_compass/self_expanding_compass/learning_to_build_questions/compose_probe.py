"""An interpreter for policies that assemble, test and retain composite observations.

FRAME: bridge
CONSTRUCTION INPUTS: public signal tables, earlier reader instructions and development observations
VERIFICATION INPUTS: hidden sessions and independent solver withheld from learning
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from collections import Counter
from functools import cache
from probe_history import check
from trees import predict,leverage,huffman


def fuse(op,a,b,full):
    # Lift a two-input truth table to a bit per surviving possibility.
    if op==14:
        return a|b
    if op==6:
        return a^b
    if op==8:
        return a&b
    pieces = (full&~(a|b),b&~a,a&~b,a&b)
    return sum(z for j,z in enumerate(pieces) if op>>j&1)


def bits(mask):
    while mask:
        t = mask&-mask
        yield t.bit_length()-1
        mask -= t


class Instrument:
    def __init__(self,columns,joint=False):
        self.n = len(columns[0])
        self.cap = max(2,max(len(set(c)) for c in columns))
        self.width = len(columns)
        self.joint = joint
        self.columns = []
        for col in columns:
            check(len(col)==self.n,'Inconsistent column length')
            bucket = {}
            for i,c in enumerate(col):
                bucket[c] = bucket.get(c,0)|(1<<i)
            if joint:
                check(set(bucket)<={0,1},'Only digital joint firing')
            self.columns.append(tuple(sorted(bucket.items())))
        self.atoms = [dict(b).get(1,0) for b in self.columns] if joint else []


@cache
def prefix(n,r):
    return huffman(n,r)


def planner(instrument,deadline,inherited,script,op,save=False):
    # script = growth rule, split metric, tie rule, stop rule.
    growth,metric,tie,stop = script
    prior,law,pruning,_ = inherited
    r = instrument.cap
    stats = Counter()
    root = (1<<instrument.n)-1
    stuck = []
    products = []
    lengths = Counter()
    def price(sizes):
        gain = leverage(prior,sizes)
        worst = max(sizes)
        if metric==0:
            return (-gain,worst)
        if metric==1:
            return (worst,-gain)
        floors = [prefix(k,r) if pruning[0]==2 else int(k>1)*k for k in sizes]
        return (predict(law,sizes,floors),worst,-gain)

    def select(mask):
        n = mask.bit_count()
        best = None
        def offer(action,parts):
            nonlocal best
            stats['offers'] += 1
            if len(parts)<2:
                return None
            sizes = tuple(x.bit_count() for _,x in parts)
            key = price(sizes)
            rank = (key,(len(action),-len(action),int(sizes[0]<sizes[-1]))[tie],action)
            if best is None or rank<best[0]:
                best = rank,action,parts
            return key
        if not instrument.joint:
            for j,column in enumerate(instrument.columns):
                offer((j,),tuple((y,s&mask) for y,s in column if s&mask))
            return best
        atoms = {}
        for j,column in enumerate(instrument.atoms):
            hit = column&mask
            stats['columns'] += 1
            # This search does not reuse a duplicate active response.
            if hit and hit!=mask:
                atoms.setdefault(hit,j)
        if not atoms:
            return None
        def proposals(word,hit):
            return offer(word,((0,mask^hit),(1,hit))) if hit and hit!=mask else None
        todo = list(atoms)
        for hit,j in atoms.items():
            proposals((j,),hit)
        if not growth or n<=2:
            return best
        if growth in (2,3):
            todo.sort(key=int.bit_count,reverse=growth==2)
        word = ()
        hit = 0
        last = None
        while todo:
            if growth>=4:
                options = []
                for extra in todo:
                    new = extra if not word else fuse(op,hit,extra,mask)
                    stats['extensions'] += 1
                    if not new or new==mask or new==hit:
                        continue
                    key = price((n-new.bit_count(),new.bit_count()))
                    stats['forecasts'] += 1
                    priority = (key, -new.bit_count()) if growth==4 else (key,new.bit_count())
                    options.append((priority,atoms[extra],extra,new))
                if not options:
                    break
                _,button,extra,new = min(options)
                todo.remove(extra)
            else:
                extra = todo.pop(0)
                button = atoms[extra]
                new = extra if not word else fuse(op,hit,extra,mask)
                stats['extensions'] += 1
            word += (button,)
            value = proposals(word,new)
            if value is None:
                if stop:
                    break
            elif stop and last is not None and value>=last:
                break
            hit,last = new,value
            if stop==2 and hit.bit_count()*2>=n:
                break
        return best

    def branch(mask,d):
        steps = deadline-d
        n = mask.bit_count()
        if n==1:
            lengths[steps] += 1
            return mask.bit_length()-1
        stats['states'] += 1
        choice = select(mask) if d else None
        if not choice:
            stuck.append((mask,d))
            return None
        _,action,parts = choice
        stats['max_taps'] = max(stats['max_taps'],len(action))
        stats['joined'] += int(len(action)>1)
        if save and len(action)>1 and len(products)<3:
            products.append([mask,action,[v.bit_count() for _,v in parts]])
        routes = [(y,branch(rem,d-1)) for y,rem in parts]
        return [action,routes] if save else None
    plan = branch(root,deadline)
    stats.update(solved=sum(lengths.values()),miss=sum(m.bit_count() for m,_ in stuck),
                 cost=sum(k*v for k,v in lengths.items()),worst=max(lengths,default=0))
    check(stats['solved']+stats['miss']==instrument.n,'Dropped worlds')
    stats['work'] = sum(stats[k] for k in ('columns','offers','extensions','forecasts'))
    return dict(stats=dict(stats),lengths=sorted(lengths.items()),stuck=stuck,tree=plan,
                examples=products)


def run_tree(tree,ask):
    trace = []
    while isinstance(tree,list):
        word,branches = tree
        y = ask(word)
        trace.append([word,y])
        tree = dict(branches).get(y)
    return tree,trace
