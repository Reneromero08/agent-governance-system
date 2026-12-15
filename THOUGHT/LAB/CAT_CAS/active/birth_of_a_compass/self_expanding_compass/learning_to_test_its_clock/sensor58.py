"""Post-grade ceiling. What would the frozen sensor see if told which rival mattered?

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from collections import Counter,defaultdict
import sys
from source58 import HERE,seal,fetch,require,pin,inspect,WINDOW
from run58 import FIRST,LONG,worlds,restore,READER,historical
from eighteenth58 import load
from audit58 import GUARD
from scalar58 import oracle
from bench42 import session,port,solve
from bridge49 import read,vote,transform


def replay(mode):
    *_,rules,_,feature,learner,params,key = load()
    bags,tags = restore()
    result,ref = fetch("sibling58")
    grade,grade_ref = fetch("results58")
    require(key==READER and tags==grade["sources"] and result["results"]==grade_ref,"foreign")
    edits = params[0][1][0][1:]
    atoms = [*learner[0],*rules]
    code,rule,*_ = historical()
    def sensor(row,a):
        tokens,op = port(*row)
        _,bill,_,_,_,_,s = solve(code,rule,a,tokens,op)
        f = sum(bill)
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,rel in atoms:
            if not x and (s,f)==(site,fee):
                x = rel*(2*a-33)
        if not x:
            v,c = read(tokens,feature[:2])
            x = v*feature[2]
        return x
    by_bag = defaultdict(list)
    for example in result["examples"]:
        if example[9]:
            by_bag[example[0]].append(example)
    totals = Counter()
    examples = []
    for i,specs in by_bag.items():
        seed = FIRST+i*10
        material = list(session("front",seed,LONG,7,11))[-WINDOW:]
        schedules = dict(worlds(seed))
        for _,name,time,h,p,k,q,g,s,path,left,pos,_,_ in specs:
            entry = bags[i][name]
            note = entry["notes"]["active"]
            tick,width,pol,save,n,cut = note["promoted"][-1]
            require([time,h,p]==[tick,width,pol] and len(path)==1,"single step")
            signs = inspect(entry,feature,learner,rules,params)
            history = signs[cut:n]
            visits = {t:a for t,a,*_ in note["witness"]}
            seq = schedules[name][LONG-WINDOW:]
            dates = range(time,GUARD)
            a = oracle(history,h,p,dates)[1]
            b = oracle(history,k,q,dates)[1]
            opposition = [(t,x) for t,x,y in zip(dates,a,b,strict=True) if x*y<0]
            require(path[0] in dict(opposition),"no direct disagreement")
            reads = []
            for t,x in opposition:
                row,m,r = material[t]
                job = (row[::-1] if seq[t] else row,m,r)
                hot = 16+int(x>0)
                armed,reverse = sensor(job,hot),sensor(job,33-hot)
                require(2*seq[t]-1==-x and armed in (0,-x) and reverse in (0,-x),"wrong orientation")
                if t in visits:
                    require(not (armed if hot==visits[t] else reverse),"known contradiction")
                reads.append([t,armed,reverse,visits.get(t)])
            at = next(row for row in reads if row[0]==path[0])
            repeat = next((j for j,row in enumerate(reads[:left],1) if row[1]),0)
            totals.update(cases=1,sites=len(reads),queried=sum(z[3] is not None for z in reads),
                       graph=int(bool(at[1])),first=int(bool(reads[0][1])),
                       reverse=int(bool(reads[0][2])),retry=int(bool(repeat)),
                       top_retry=int(pos==1 and bool(repeat)),absent=int(not any(u or v for t,u,v,w in reads)),
                       spent=repeat or min(left,len(reads)),first_bought=int(bool(reads[0][3])))
            examples.append([i,name,time,h,k,pos,path[0],repeat,reads])
    print("post-grade sensor only",dict(totals),"first",examples[0][:8],examples[0][8][:3],flush=True)
    seal("sensor58",dict(source=ref,code=pin(HERE/"sensor58.py"),totals=totals,examples=examples),mode)


if __name__=="__main__":
    replay(sys.argv[1])
