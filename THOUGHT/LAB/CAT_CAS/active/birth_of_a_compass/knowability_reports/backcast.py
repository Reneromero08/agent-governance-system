"""Induce an expression and turn its own exact matches into boundary labels.

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash backcast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim
"""
from collections import Counter
import torch
import numpy as np
import recoup
from recoup_bank import check
import recoup_lab as tape

UNIT = 65536
FIXED = ('raw','input','output','first','last','votes','nearest','scale','signed')
VARIANTS = ('learned','linear','rotate','cold')
EXTRAS = ('end','rollback')
ALL = VARIANTS+EXTRAS+FIXED


def backwards(ops,endpoint):
    x = [v.clone() for v in endpoint.chunk(2,1)]
    states,cols = [],[]
    for j in reversed(range(len(ops))):
        src,dst = j%2,1-j%2
        m = ops[j]
        z = torch.bmm(x[src].unsqueeze(1),m).squeeze(1)*UNIT
        q = torch.round(z)
        states.append(tape.tape(torch.cat(x,dim=1)))
        cols.append((z,q,x[src].norm(dim=1,keepdim=True).expand_as(z),
                     x[dst]*UNIT,m.norm(dim=1)))
        x[dst] = x[dst]-q/UNIT
    return np.stack(states[::-1],axis=1),torch.cat(x,dim=1),cols[::-1]


def signed_terms(limit):
    return sorted(((a,b) for a in range(-limit,limit+1) for b in range(-limit,limit+1)
                   if abs(a)+abs(b)<=limit),key=lambda p:(abs(p[0])+abs(p[1]),*p))


class Views:
    def __init__(self,c,u,target,reply,prior):
        self.ops = tape.coefficients(c,u)
        self.p,self.guess,cols = backwards(self.ops,target)
        self.q,self.next,_ = backwards(self.ops,reply)
        for x,y in ((self.guess,target),(self.next,reply)):
            check(torch.equal(tape.native(c,u,x),y),'local forecast roundtrip')
        self.n,self.l,self.d = self.p.shape
        self.row = np.arange(self.n)
        self.last = np.full(self.n,self.l-1,dtype=int)
        delta = self.q-self.p
        paired = delta.reshape(self.n,self.l,2,-1)
        j = np.arange(self.l)
        self.change = paired[:,j,1-j%2,:]
        self.other = paired[:,j,j%2,:]
        raw = []
        for i,(z,q,n,dest,m) in enumerate(cols):
            h = u[i//4].norm(dim=1,keepdim=True).expand_as(z)
            raw.append(torch.stack([z,q,n,dest,h,m]).numpy())
        data = np.stack(raw,axis=2)
        self.data = data
        features = {}
        for key,val in [('first',paired[:,:,0]),('second',paired[:,:,1]),('full',delta)]:
            a = np.abs(val).astype(float)
            for name,col in [('L1',a.sum(2)),('L2',np.linalg.norm(a,axis=2)),
                             ('max',a.max(2)),('count',(a!=0).sum(2))]:
                features[key+'.'+name] = col.astype(float)
        labels = ['pre','rounded','active','destination','conditioning','column','residue','score']
        inherited = recoup.columns(data,prior['words'])[6:8]
        ids = recoup.contexts(data,prior)
        fields = list(data)+inherited+[(ids==i).astype(float) for i in range(4)]
        labels += ['leaf'+str(i) for i in range(4)]
        for index,(key,val) in enumerate(zip(labels,fields,strict=True)):
            if index==6:
                self.cold_size = len(features)
            for tag,a in [('',val),('abs.',np.abs(val))]:
                for wt,v in [('',a),('weighted.',a*np.abs(self.change))]:
                    features[tag+wt+key+'.sum'] = v.sum(2)
                    features[tag+wt+key+'.max'] = v.max(2)
        self.names = list(features)
        self.features = np.stack(list(features.values())).astype(float)
        check(np.isfinite(self.features).all(),'feature domain')

    def supervision(self,known):
        x = list(known.chunk(2,dim=1))
        states = []
        for i,m in enumerate(self.ops):
            a = torch.bmm(x[i%2].unsqueeze(1),m).squeeze(1)
            x[1-i%2] = x[1-i%2]+torch.round(a*UNIT)/UNIT
            states.append(tape.tape(torch.cat(x,dim=1)))
        return np.stack(states,axis=1)

    def expr(self,op):
        return self.p*op[0]+self.q*op[1]

    def unwind(self,op,choice):
        # Work only on the receiver. Each row starts at its chosen boundary.
        vals = self.expr(op)[self.row,choice]
        x = list((torch.from_numpy(vals).double()/UNIT).chunk(2,dim=1))
        for j in reversed(range(self.l)):
            a = torch.bmm(x[j%2].unsqueeze(1),self.ops[j]).squeeze(1)
            use = torch.from_numpy(choice>=j)[:,None]
            x[1-j%2] = x[1-j%2]-torch.where(use,torch.round(a*UNIT)/UNIT,0.)
        return torch.cat(x,dim=1)

    def cuts(self):
        return torch.stack([self.unwind((2,-1),np.full(self.n,i,dtype=int))
                            for i in range(self.l)],dim=1)

    def analytic(self,answers):
        match = (self.other==0).all(2)&(self.change!=0).any(2)
        z,q,n,_,_,weight = self.data
        used = self.change!=0
        distance = .5-np.abs(z-q)
        scaled = distance/np.maximum(n*weight,1.e-12)
        direction = (np.sign(self.change)==np.sign(z-q))&used
        single = (np.abs(self.change).sum(2)==1)&direction.any(2)
        def choose(field,permitted=match):
            masked = np.where(permitted,field,np.inf)
            return np.where(permitted.any(1),masked.argmin(1),self.last)
        pos = np.broadcast_to(np.arange(self.l),match.shape)
        raw = np.where(used,distance,np.inf).min(2)
        adj = np.where(used,scaled,np.inf).min(2)
        consistent = np.where((single&match).any(1)[:,None],single&match,match)
        vote = []
        for v in answers.numpy():
            ids = [row.tobytes() for row in v]
            counts = Counter(ids)
            vote.append(max(range(self.l),key=lambda i:counts[ids[i]]))
        return dict(first=choose(pos),last=choose(-pos),votes=np.array(vote),
                    nearest=choose(raw),scale=choose(adj),signed=choose(adj,consistent))


def hit_count(indices,labels):
    return int(labels[np.arange(len(indices)),indices].sum())


def ranks(data,ids):
    out = []
    for i in ids:
        col = data.features[i//2]*(1 if i%2==0 else -1)
        order = np.argsort(-col,axis=1,kind='stable')
        out.append(1.-np.argsort(order,axis=1)/(data.l-1))
    return np.stack(out,axis=2)


def induce(data,truth,kind):
    best = None
    table = []
    for op in signed_terms(1 if kind=='linear' else 3):
        ok = (data.expr(op)==truth).all(axis=2)
        score = (int(ok.any(1).sum()),int(ok.sum()))
        table.append([list(op),*score])
        if best is None or score>best:
            best,selected,labels = score,op,ok
    # The second objective does not exist until an operator has been elected.
    count = data.cold_size if kind=='cold' else len(data.names)
    ranking = []
    for i in range(2*count):
        order = np.argsort(-ranks(data,[i])[:,:,0],axis=1,kind='stable')
        hits = np.take_along_axis(labels,order,axis=1)
        pairs = int((np.cumsum(hits,axis=1)*~hits).sum())
        ranking.append((int(hits[:,0].sum()),pairs,-i))
    scores = sorted(ranking,reverse=True)[:3]
    ids = [-k for a,b,k in scores]
    names = [('+' if i%2==0 else '-')+data.names[i//2] for i in ids]
    return list(selected),ids,labels,dict(expressions=table,coverage=list(best),
                                        features=names,ranks=[list(v[:2]) for v in scores])
