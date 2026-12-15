"""Meter one arm per purchase. Replay with all unbought observations removed.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from transfer48 import require,checksum,vote,transform
from buyer48 import play,WINDOW
from acquire47 import context,audit


def read(book,atoms,program,params,max_paid,style,coin):
    edits = params[0][1][0][1:]
    calls = []
    extra = []
    def sense(t,a):
        require(0<=t<WINDOW-1 and a in (16,17) and (not calls or t>calls[-1][0]),"query")
        _,_,costs,sites = book[t]
        f,s = costs[a],sites[a]
        calls.append((t,a,s,f))
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,rel in atoms:
            if not x and (s,f)==(site,fee):
                x = rel*(2*a-33)
                extra.append([t,x])
        return x
    pred,info = play(program,params[2],sense,max_paid,style,coin)
    require(len(calls)==info["used"] and 0<len(calls)<max_paid,"bill")
    last = book[-1][2][calls[-1][1]]
    charge = sum(info["work"].values())
    charge += sum(f for _,_,_,f in calls)+last+len(calls)
    charge += sum(x[1]!=y[1] for x,y in zip(calls,calls[1:]))
    charge += (1+len(edits)+3*len(atoms))*len(calls)
    row = [pred,len(calls)+1,charge,int(bool(pred))]
    return row,dict(**info,trace=checksum([calls,last]),new=extra),calls,last


def metered(book,*args):
    row,info,calls,last = read(book,*args)
    sparse = [None]*WINDOW
    for t,a,s,f in calls:
        sparse[t] = (None,None,{a:f},{a:s})
    sparse[-1] = (None,None,{calls[-1][1]:last},None)
    require(read(sparse,*args)==(row,info,calls,last),"unpaid input")
    return row,info


def buyers(book,learner,previous,params,coin):
    atoms,program = learner
    ctx = context(book,params)
    baseline,details = audit(book,ctx,params[2],previous,"target")
    rows = {"r47":baseline}
    notes = {"r47":dict(trace=details["trace"])}
    q,start,tail,masks = program
    for key,cap,features,plan,style in (
        ("active",256,atoms,program,"compiled"),
        ("longer",384,atoms,program,"compiled"),
        ("small",160,atoms,program,"compiled"),
        ("tiny",102,atoms,program,"compiled"),
        ("bare",256,[],program,"compiled"),
        ("first",256,atoms,program,"first"),
        ("random",256,atoms,program,"random"),
        ("immediate",256,atoms,[q,0,tail,masks],"compiled"),
        ("rollback",256,[],[1,0,64,[1]],"first")):
        row,info = metered(book,features,plan,params,cap,style,coin)
        if key!="active":
            info["recovered"] = len(info.pop("new"))
        rows[key] = row
        notes[key] = info
    return dict(rows=rows,notes=notes)
