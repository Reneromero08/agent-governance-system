"""Independent proof, label and weight checks. No new labels enter the reader.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from math import gcd
from source53 import HERE,require,fetch,anonymous,checksum,base
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from pairs53 import paired
from clock53 import check_union,deletion,score
from thirteenth53 import load,protect,mask,reopen,m,torch,observe,stack,digits,vector,verify
from space53 import witness,choose

LOCK = "91c90ce7c8aea7a56a64dba8565bd89630e18f54ee9aa680187402899746620e"


def lean():
    src = (HERE/"Nesting.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(ref==LOCK and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("d * m","d + m"),("x t = y t","x t = x t"),("!(x u)","x u"),
                ("= some b","= none")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Nesting53.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    # Include 114 through 128. They do have legal target cells outside the audit.
    trials = 0
    for d in range(57,113):
        for n in (2,3,5):
            for p in (-1,1):
                a,c,k = paired(d,n,p,31891+trials)
                def value(t):
                    return a[t%d]*p**(t//d%2)
                def other(t):
                    return c[t%len(c)]*(p**n)**(t//len(c)%2)
                require([j for j in range(d*n) if value(j)!=other(j)]==[k] and
                        all(value(t)==other(t) for t in range(4063,4095)) and
                        any(value(t)!=other(t) for t in range(4096,4224)),"counterfactual")
                trials += 1
    require(deletion([(0,1),(1,-1),(2,1),(3,-1)],2,-1)==(2,[1,2])
            and score(3,2,2)==8,"tie")
    checks = 0
    for d in range(1,5):
        for p in (-1,1):
            for cells in product((-1,0,1),repeat=d):
                views = set()
                for fill in product((-1,1),repeat=d):
                    if all(x in (0,s) for x,s in zip(cells,fill,strict=True)):
                        views.add(tuple(fill[t%d]*p**(t//d%2) for t in range(-2,6)))
                answer = next(iter(views)) if len(views)==1 else None
                require(check_union([(list(cells),p)],-2,6)==answer,"agreement")
                checks += 1
    require(check_union([([1],1),([-1],1)]) is None and check_union([]) is None,"union")
    print("tested pairs",trials,"partial clocks",checks,flush=True)


def reference(events):
    """Direct scalar majority search. No bit folding or lower-bound pruning."""
    choices = []
    penalty = (len(events)-1).bit_length()+1
    for d in range(1,640):
        for p in (1,-1):
            sums = [0]*d
            occupied = set()
            for t,x in events:
                occupied.add(t%d)
                sums[t%d] += x if p==1 or t%(2*d)<d else -x
            k = (len(events)-sum(abs(s) for s in sums))//2
            if not k:
                if d<57 or len(occupied)==len(events):
                    return False,None
                if not choices or min(choices)[0]>=len(occupied):
                    return True,None
                size,f,neg = min(choices)
                z = gcd(d,f)
                return True,[[d,p,len(occupied)],[d//z,f//z,-neg,p],f,len(occupied)-size]
            if d>=57:
                choices.append((len(occupied)+k*penalty,d,-p))
    return False,None


def induction():
    obj,_ = fetch("school53")
    seqs,bill = anonymous()
    require(bill==obj["bill"] and checksum(seqs)==obj["histories"],"projection drift")
    study = obj["study"]
    certs = {i:(e,rule,d,removed,value) for i,e,rule,d,removed,value in study["certificates"]}
    valid = 0
    votes = Counter()
    for i,s in enumerate(seqs):
        ok,r = reference(s)
        valid += int(ok)
        require((r is not None)==(i in certs),"mask drift")
        if r:
            e,rule,d,removed,value = certs[i]
            require(r==[e,rule,d,value],"different minimum")
            keep = [(t,x) for t,x in s if t not in set(removed)]
            from verify50 import scalar
            slot = scalar(keep,d,rule[2])
            require(slot is not None and all(slot[t%d]!=x*rule[2]**(t//d%2)
                    for t,x in s if t in removed),"not a falsifier")
            votes[tuple(rule)] += 1
    win,v = votes.most_common(1)[0]
    require(valid==study["eligible"] and list(win)==study["rule"] and v==study["modes"][0]
            and v-1>max(study["modes"][1:]+[votes.most_common(2)[1][1]]),"selection")
    print("scalar agreement",len(seqs),valid,"masks",len(certs),"winner",win,v,
          "offline",sum(study["work"].values())+bill["projection"],flush=True)


def compact():
    """A simpler control for the writer. Remove padding during write and reinsert for checking."""
    a = torch.eye(3,dtype=torch.double)[:2]
    b = torch.cat((torch.eye(3,dtype=torch.double)[2:],a[0:1]*0))
    for v in (2.,0.):
        k,norm,_ = witness(a,b,torch.tensor([.5,v],dtype=torch.double))
        require(k==3 and norm==v,"left-null witness")
    require(choose(a,b,1)==[0],"row selection")
    relation,*config,tag = load()
    reader,digest = fetch("reader53")
    study,key = fetch("school53")
    require(key==reader["lesson"] and digest==tag,"lineage")
    obj = base.fetch("reader52")[0]["writer"]
    old = reopen(obj["weights"])
    new = reopen(old.export())
    allowed = mask(old)
    baseline = observe(m.extend(m.project(old)))
    message = study["study"]["program"]
    raw = digits(53,message)
    ids = list(range(8+4*len(message)))+list(range(60,64))
    positions = list(range(768))+[768+i for i in ids]
    target = torch.cat((protect(old),baseline+torch.tensor(raw,dtype=torch.double)*m.live.UNIT/3))[positions]
    ranks = []
    for _ in range(12):
        v = target-torch.cat((protect(new),observe(new)))[positions]
        if float(v.abs().max())<3e-12:
            break
        jac = stack(new,[13])[positions]
        ranks.append(m.rank(jac))
        require(ranks[-1]==len(positions),"compact rank")
        x = vector(new)
        x[allowed] += torch.linalg.lstsq(jac,v,driver="gels").solution
        m.write(new,x)
    else:
        raise ValueError("compact failed")
    verify(new,old,config[-1][0][2],vector(old)[allowed].numpy().astype("<f8").tobytes().hex())
    compressed = [0]*64
    values = (observe(new)-baseline)*3/m.live.UNIT
    for j in ids:
        compressed[j] = float(values[j])
    require(list(m.read(53,compressed))==message,"compact decode")
    print("unpadded control",ranks,"digits",len(ids),"rule",relation,flush=True)


if __name__=="__main__":
    lean()
    small()
    compact()
    induction()
