"""Score without feeding labels or controls into the released decoder.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: frozen sites and anonymized answers.
VERIFICATION INPUTS: scoring key, both raw tapes, CatOS, reduced lattice forms.
"""
from design import R,D,S,A,EPS,OUT,ERR,PI,load,save,require,roof,HERE
from fractions import Fraction as Q
from source import coefficients,forms,count,mass
import sys
sys.path.insert(0,str(HERE.parent/"epstein"))
from panel import catos,derivative,invert


def catos_shells(panel):
    # 4n=z^2+d*y^2 forces z,y of equal parity. Then x=(z-y)/2.
    obj=catos(256)
    for d in panel:
        rect=invert(derivative(obj,d),range(1,257))
        require(all(rect[4*n-1]==count(forms(d)[0],n)
                    for n in range(1,65)),"CatOS principal form check")
    return len(panel)*64


def wide():
    fs=forms(155)
    require(fs==((1,1,39),(3,1,13),(5,5,9)) and sum(map(mass,fs))==4,
            "folded classes")
    require(mass(fs[-1])==1 and mass(fs[1])==2,"cyclic order four")
    response=count(fs[0],5)-count(fs[-1],5)
    require(response==-1 and 155==5*31,"missing harmonic")
    return dict(target=31,foreign=155,alias_index=5,coefficient=response)


def score():
    schedule,obs,right,key,answers=map(load,["schedule","left","right","key","answers"])
    fields=schedule["fields"]
    panel=key["panel"]
    bound=Q(schedule["path"][-1]["bound_e15"],10**15)
    require(len(obs)==len(right)==len(key["labels"])==len(answers)==6,"count")
    trials=[]
    same_control=[]
    locked=[]
    for label,p,q,x in zip(key["labels"],obs,right,answers):
        require(len(x)==len(fields),"every field")
        weights={d:Q(0) for d in fields}
        for d,i,w in label["terms"]:
            weights[d]+=Q(w)
        require(sum(weights.values())==1 and min(weights.values())>=0,"support")
        err=max(abs(Q(t,OUT)-weights[d]) for t,d in zip(x,fields))
        require(err<=bound,"field mass outside guarantee")
        mid=x[fields.index(panel[1])]
        if label["case"]=="near":
            require(Q(mid,OUT)+bound<1,"undetected substitution")
        if weights[panel[1]]==1 or label["case"] in ("near","balanced"):
            if label["case"]!="same":
                same_control.append(p[0])
        if label["case"]!="same":
            locked.append(q)
        trials.append(dict(case=label["case"],actual=[str(weights[d]) for d in panel],
                           estimated=[x[fields.index(d)] for d in panel],
                           max_error_e15=-(-err*10**15//1)))
    require(len(same_control)==3 and len(set(map(tuple,same_control)))==1,"real witness")
    require(all(e==[0,2**32,0] for q in locked for e in q),"right witness")
    require(all(coefficients(d,-1)[:2]==[1,0] for d in panel),"first pair")
    tail3=R(3)**(1-S)*(1+3/(S-2))
    require(tail3<EPS/2,"uniform right overlap")
    phase=PI*A*A/(2*(D-A))
    rho=phase.exp()-1
    require(rho<1,"DFT perturbation")
    uniform=ERR/((1-rho)*(R(D-A)/D)**28)
    require(uniform<R(10)**-6,"uncalibrated full-grid theorem")
    return dict(trials=trials,output_scale=OUT,real_overlap=same_control[0],
                raw_exponents=[min(v[0] for p in obs for v in p),max(v[0] for p in obs for v in p)],
                right_common=len(locked),right_tail_e15=roof(tail3),wide=wide(),
                principal_counts=catos_shells(panel),rho_e6=roof(rho,10**6),
                full_theory_e15=roof(uniform),paired_sites=len(obs[0])*len(obs))


if __name__=="__main__":
    data=score()
    save("grade",data)
    print(data["principal_counts"],data["right_common"],data["full_theory_e15"],
          max(r["max_error_e15"] for r in data["trials"]))
