"""Score only after prediction seal. No re-entry to the reader.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: frozen capacities, projectors, answer intervals, template comparator.
VERIFICATION INPUTS: withheld source recipes, additional heights and prime truth.
"""
from collections import Counter
from units25 import N,S,EPS,TEST,TRAIN,QS,DS,read,save,pin,need,primes,dot
from waves25 import ctx,setup,observe,mode_rows,get
from phase25 import R,M,block,unpack,pack,residual,real_rows
from templates25 import all_labels,sealed
from ref25 import truth


def encloses(word,x):
    return abs(x*S-word[0])<word[1]


def projected(labels,cols,info):
    z=mode_rows(labels,TEST)
    ctx.prec=320
    y=observe(z,cols)
    checks=wrong=wave_cells=0
    W=M([[R(w[i])/sum(w) for w in cols] for i in range(N)])
    for g,words in info["projections"].items():
        p=block(words)
        wp=W*p
        for i,(tag,_) in enumerate(labels):
            for j in range(N):
                need((W[i,j] if g==tag else R(0)) in wp[i,j],"W P")
        a=M(residual(g,y,TEST,"main"))*p
        b=M(residual(g,y,TEST,"quarter"))*p
        need(all(0 in x for row in a.tolist() for x in row),"future phase")
        need(any(0 not in x for row in b.tolist() for x in row),"quarter-turn leaked")
        checks+=a.nrows()*a.ncols()
        wrong+=1
        zy=M(real_rows(y))*p
        for t,row in enumerate(z):
            for j,w in enumerate(cols):
                part=sum(v*c for v,c,(tag,_) in zip(row,w,labels,strict=True) if tag==g)/sum(w)
                need(part.real in zy[2*t,j] and part.imag in zy[2*t+1,j],"partial wave")
                wave_cells+=1
    return y,dict(phase_cells=checks,rejected_turns=wrong,complex_components=wave_cells,
                  matrix_cells=len(info["groups"])*N*N)


def spans(labels,groups,rules,values):
    result=[]
    for g,u in zip(groups,rules,strict=True):
        xs=[x for x,(gg,_) in zip(values,labels,strict=True) if gg==g]
        lo,hi=min(xs,key=float),max(xs,key=float)
        need(all((x.overlaps(lo) or lo<x) and (x.overlaps(hi) or x<hi) for x in xs),"ordering")
        if u is None:
            need(hi-lo>R(1)/10,"nonconstant")
        else:
            need(all(x==u for x in xs),"symbol or shell")
        result.append((lo,hi))
    return result


def ceiling(x):
    return int(x.abs_upper().ceil().unique_fmpz())


def audit(i,info,b,template,all_truth):
    labels,cols,extra=setup(i)
    groups=info["groups"]
    main=info["main"]
    need(Counter(g for g,j in labels)==main["survivors"] and
         main["capacity"]==N and main["counts"]==1,"inventory")
    ctrls=info["controls"]
    need(main["one_column"]==0 and ctrls["short"]["counts"]>1 and
         all(ctrls[k]["capacity"]<N for k in ("shift","quarter","parity")),"phase controls")
    y,record=projected(labels,cols,info)
    table=all_labels()
    key=[table.index(x) for x in labels]
    coefficients=[[r[j] for j in key] for r in all_truth]
    edges=[spans(labels,groups,rules,v) for rules,v in zip(b["rules"],coefficients,strict=True)]
    parts={g:[k for k,(tag,_) in enumerate(labels) if tag==g] for g in groups}
    subgroup=Counter()
    worst=largest=all_worst=uncertified=coverage=decided=0
    max_mass_error=max_mass_radius=max_full_error=max_full_radius=0
    max_unknown=0
    byrow=[]
    example=None
    successes=width_misses=0
    for j,(w,masses,answers,drow) in enumerate(zip(cols+extra,b["masses"],b["answers"],template,strict=True)):
        tag="original" if j<N else ("single" if sum(w)==1 else "new_blend")
        rep=[R(sum(w[k] for k in parts[g]))/sum(w) for g in groups]
        for m,x in zip(masses,rep,strict=True):
            need(encloses(m,x),"mass")
            max_mass_error=max(max_mass_error,ceiling(m[0]-S*x))
            max_mass_radius=max(max_mass_radius,m[1])
        truevec=[w[key.index(k)] if k in key else 0 for k in range(len(table))]
        need(all(encloses(a,R(n)/sum(w)) for a,n in zip(drow,truevec,strict=True)),"dictionary weights")
        full=[unpack(a) for a in drow]
        n_ok=n_geom=0
        for p,ans,v,edge,fullv in zip(primes(),answers,coefficients,edges,all_truth,strict=True):
            actual=dot(v,w)/sum(w)
            lo=dot(rep,[t[0] for t in edge])
            hi=dot(rep,[t[1] for t in edge])
            need((lo<=actual or lo.overlaps(actual)) and (actual<=hi or actual.overlaps(hi)),"fiber")
            width=hi-lo
            fullpred=pack(dot(fullv,full))
            need(encloses(fullpred,actual),"template response")
            max_full_error=max(max_full_error,ceiling(fullpred[0]-actual*S))
            max_full_radius=max(max_full_radius,fullpred[1])
            successes+=int(fullpred[1]<=EPS)
            if width*S>2*EPS:
                need(ans is None,"unresolved block")
                if example is None:
                    example=dict(row=j,p=p,values=[pack(z) for z in (lo,actual,hi)],
                                 active={g:[pack(x) for x in (m,l,h)] for g,m,(l,h) in
                                         zip(groups,rep,edge,strict=True) if h-l>R(1)/10})
                n_geom+=1
                width_misses+=1
            else:
                need(abs(width)*S<1,"unexpected tiny nonzero spread")
                # Diagnostic only. Test already sealed centers, never reissue a forecast.
                central=sum(m[0]*l for m,(l,h) in zip(masses,edge,strict=True) if l==h)
                all_worst=max(all_worst,ceiling(central-actual*S))
                decided+=1
                if ans is None:
                    uncertified+=1
            if ans is not None:
                need(ans[1]<=EPS and encloses(ans,actual),"answer")
                worst=max(worst,ceiling(ans[0]-actual*S))
                largest=max(largest,ans[1])
                n_ok+=1
        coverage+=n_ok
        subgroup[tag]+=n_ok
        byrow.append(dict(tag=tag,calls=n_ok,block_lost=n_geom,unproved=64-n_ok-n_geom,
                          max_radius=max(v[1] for v in masses)))
    need(len(byrow)==44 and len(edges)==64 and coverage+uncertified+width_misses==44*64,"denominators")
    record.update(labels=labels,hidden=cols+extra,certified=coverage,byrow=byrow,totals=dict(subgroup),
                  max_error_units=worst,max_radius_units=largest,identified_by_totals=decided,
                  phase_only_lost=width_misses,unproved=uncertified,first_ambiguity=example,
                  unrounded_fixed_center_max_units=all_worst,mass_error_units=max_mass_error,
                  mass_radius_units=max_mass_radius,template=dict(certified=successes,
                  error_units=max_full_error,radius_units=max_full_radius))
    return y,record


def main():
    sealed()
    a,b,c=map(read,("inferred","predictions","dictionary"))
    need(a["data"]==pin("observed.json") and b["inference"]==pin("inferred.json") and
         b["queries"]==pin("queries.json") and b["primes"]==primes() and
         c["labels"]==[list(x) for x in all_labels()] and c["seal"]==pin("predictions.json"),"pins")
    ctx.prec=512
    values=[[truth(g,j,p) for g,j in all_labels()] for p in primes()]
    rows=[]
    waves=[]
    for i,(x,y,z) in enumerate(zip(a["panels"],b["panels"],c["weights"],strict=True)):
        test,record=audit(i,x,y,z,values)
        print(i,record["certified"],record["totals"],record["template"],flush=True)
        waves.append(test)
        rows.append(record)
    need(len(rows)==2,"pair")
    counts={tag:sum(get(g,t)[1] for g in {g for r in rows for g,_ in r["labels"]}
                    if g[0]==tag for t in TEST) for tag in ("C","Q")}
    save("holdout",dict(heights=TEST,panels=waves,calls=counts,
                        responses=[[pack(x) for x in row] for row in values]))
    save("scores",dict(panels=rows,S=S,EPS=EPS,truth=pin("holdout.json"),
                       baseline=pin("dictionary.json"),forecasts=pin("predictions.json"),
                       pass_all=rows[0]["certified"]==2816 and rows[1]["totals"]["original"]>0
                       and rows[1]["phase_only_lost"]>0))


if __name__=="__main__":
    main()
