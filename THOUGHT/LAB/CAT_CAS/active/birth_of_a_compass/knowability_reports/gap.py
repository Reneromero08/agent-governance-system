"""One open cell generates two live hypotheses and a path back to a marker.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_gap.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, filling missing proof cells by generating rivals and new detectors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation columns of unknown size
"""
from growth import Limit,mix,readout
from roles import Session


class Memory:
    def __init__(self):
        self.errors = [0.0]*32
        self.bins = [{} for _ in self.errors]

    def pick(self):
        return min(range(32),key=self.errors.__getitem__)

    def forecast(self,mask,f):
        count,hits = self.bins[mask].get(f&mask,(0,0))
        return (hits+0.5)/(count+1)

    def learn(self,rows):
        for mask,hist in enumerate(self.bins):
            for f,b in rows:
                self.errors[mask] += (self.forecast(mask,f)-b)**2
                pair = hist.setdefault(f&mask,[0,0])
                pair[0] += 1
                pair[1] += b

    def counters(self):
        return 32+2*sum(map(len,self.bins))


def discover(port,stocks,memory=None,order='learn',deny=lambda p:False):
    live = Session(port)
    for c in stocks[1:]:
        live.buy(c)
    names = [dict(sample=c,probe=(c,'?'),parent=None,batch=0) for c in stocks]
    table,refused,log = {},set(),[]
    checks = scores = 0
    status = 'open'
    model = None

    def form(i):
        return names[i]['sample']

    try:
        while True:
            n = len(names)
            available = [(len(form(i))+len(form(j)),i,j)
                         for i in range(n) for j in range(n)
                         if (i,j) not in table and (i,j) not in refused]
            if not available:
                if not refused:
                    status = 'certified'
                    model = dict(stocks=list(range(len(stocks))),
                                 samples=[form(i) for i in range(n)],
                                 lamp=[int(i==0) for i in range(n)],
                                 table=[[table[i,j] for j in range(n)] for i in range(n)])
                break
            _,x,y = min(available)
            incoming = {z for (i,j),z in table.items() if j==y}
            targets = [i for i in range(n) if i not in incoming]
            mask = memory.pick() if order=='learn' else None
            samples,feedback = [],[]
            pos = len(live.queries)
            q = form(x)
            while True:
                q = mix(q,form(y))
                ranked = []
                for i in targets:
                    c,p = names[i]['probe']
                    test = readout(p,q)
                    feat = (int(x==i)+2*(y==i)+4*(table.get((i,y))==x)
                            +8*(i<len(stocks))+16*bool(samples))
                    if order=='learn':
                        priority = -memory.forecast(mask,feat)/len(test)
                    elif order=='self':
                        priority = 0 if i==x else 1 if feat&4 else 2
                    else:
                        priority = 0
                    ranked.append((priority,len(test),i,c,test,feat))
                ranked.sort()
                if not samples:
                    # Complete this column by assigning x the first target;
                    # all other unassigned rows take remaining targets in order.
                    # The second completion flips only the sheet at (x,y).
                    first = ranked[0][2]
                end = None
                for _,_,i,c,test,_ in ranked:
                    checks += 1
                    if live.read(c,test):
                        end = i
                        break
                feedback.extend((f,int(i==end)) for _,_,i,_,_,f in ranked)
                if end is not None:
                    break
                samples.append(q)
            if memory is not None:
                memory.learn(feedback)
                scores += 32*len(feedback)
            log.append((x,y,first,end,len(samples),pos,len(live.queries),mask))
            back = end
            c,p = names[end]['probe']
            new = []
            for sample in reversed(samples):
                p = readout(p,mix('?',form(y)))
                if deny((c,p)):
                    refused.add((x,y))
                    break
                new.append(dict(sample=sample,probe=(c,p),parent=back,batch=len(log)))
                back = n+len(new)-1
            else:
                for row in new:
                    table[len(names),y] = row['parent']
                    names.append(row)
                table[x,y] = back
    except Limit:
        status = 'cap'
    return dict(steps=names,model=model,status=status,activated=list(stocks),
                reads=len(live.queries),operations=live.ops,
                query_bytes=sum(len(q)+1 for _,q in live.queries),log=log,
                checks=checks,scores=scores,counters=memory.counters() if memory else 0)
