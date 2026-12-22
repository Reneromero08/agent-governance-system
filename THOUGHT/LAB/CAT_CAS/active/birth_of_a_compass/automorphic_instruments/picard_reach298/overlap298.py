"""Audit a stopped trial. Describe only unique overlapping centers from the sealed data.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh overlap298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

from verify298 import (np,FILES,LABELS,load,check,pin,save,json,TOL,SECTORS,
                       confusion,audit)


def table(obj,key,read=False):
    return np.array([[f[key]["full"] if read and key in SECTORS else f[key]
                      for f in row["fits"]] for row in obj["rows"]])
def distances(x,y):
    return np.abs(x[:,:,None]-y[:,None,:]).max(axis=(1,2))


def run():
    paths = FILES+["verify298.py","overlap298.py"]
    pins = {p:pin(p) for p in paths}
    check([pins[p] for p in FILES]==[LABELS,
          "fc87dff0ded167ab4dc16d28280320e7ecc23dbb7523e026c10bbd2bec9d41d9",
          "05ccf24b939e0f411e493b4a4aef90552c5d7c42463eade751a658f75caae198",
          "ad44a08bd7f6fd32f0ddc3c95b66970ef285d973f8ee3a149ef4b9adbf7e7218"],"seals")
    labels,wave,values,answers = map(load,FILES)
    try:
        audit(labels,wave,values,answers)
    except ValueError as ex:
        check(str(ex)=="reference or fit","unexpected failure")
    else:
        raise ValueError("expected registered stop")

    def centers(obj):
        return np.array([[f["r"] for f in t["fits"]] for t in obj["rows"]])
    X,Y = centers(wave),centers(answers)
    dist = abs(X[:,None,:,None]-Y[None,:,None,:]).max(axis=(2,3))
    meet = dist<1e-7
    check(max(meet.sum(axis=0))<=1 and max(meet.sum(axis=1))<=1,"ambiguous")
    i,j = np.where(meet)
    missing = X[~meet.any(axis=1),0].tolist()
    extra = Y[~meet.any(axis=0),0].tolist()
    check(len(i)==20 and len(missing)==len(extra)==1,"case counts")
    reference = max(max(max(t["errors"]) for r in answers["rows"] for t in r["fits"]),
                  max(float(np.abs(np.diff(table(answers,key),axis=1)).max())
                      for key in ("odd","even","full")))
    leak = max(max(t[p]["coupling"],t["locator_leak"]) for r in wave["rows"]
               for t in r["fits"] for p in SECTORS)
    check(reference<1e-6 and leak<1e-8,"other gate")
    metrics = {p:distances(table(values,p,True)[i],table(answers,p)[j]) for p in SECTORS}
    q = table(values,"full")[i]
    truth = table(answers,"full")[j]
    sham = table(values,"sham")[i]
    metrics["pair"] = distances(q,truth).max(axis=-1)
    metrics["sham"] = distances(sham,truth).max(axis=-1)
    # This is a descriptive shift of the shared cases only.
    metrics["shift"] = distances(np.roll(q,-1,axis=0),truth).max(axis=-1)
    metrics["zero"] = distances(np.zeros_like(q),truth).max(axis=-1)
    motion = np.max(abs(q-sham),axis=-1).min(axis=1)
    cases = []
    for k,row in enumerate(labels["labels"]):
        counts = {p:int((v[:,k]<TOL).sum()) for p,v in metrics.items()}
        passed = {p:c==len(i) for p,c in counts.items()}
        worst = {p:float(v[:,k].max()) for p,v in metrics.items()}
        cases.append(dict(norm=row["norm"],predict=row["yes"],passed=passed,counts=counts,
                          worst=worst,motion=float(motion[:,k].min())))
        print(row["norm"],row["yes"],counts,worst["pair"])
    target = [x["passed"]["pair"] for x in cases]
    pred = [x["predict"] for x in cases]
    comparisons = {p:confusion([r[p] for r in labels["labels"]],target)
                   for p in ("yes","radius","single")}
    comparisons.update(reverse=confusion(pred[::-1],target),all=confusion([True]*15,target),
                       none=confusion([False]*15,target))
    for p in SECTORS:
        comparisons[p] = confusion([r[p]["yes"] for r in labels["labels"]],
                                   [x["passed"][p] for x in cases])
    best = [confusion([j<k for j in range(15)],target)["correct"] for k in range(16)]
    result = dict(inputs=pins,registered_score=None,reason="ordered spectral mismatch",
                  scope="post-trial intersection only",masked_only=missing,reference_only=extra,
                  ordered_max=float(dist.diagonal().max()),matched_max=float(dist[i,j].max()),
                  reference=reference,coupling=leak,indices=list(zip(i.tolist(),j.tolist())),
                  levels=X[i,0].tolist(),cases=cases,comparison=comparisons,
                  radius_prefix_correct=best,errors={k:v.tolist() for k,v in metrics.items()})
    print(comparisons,reference,leak,result["matched_max"],best)
    json.dumps(result,allow_nan=False)
    check(all(pin(p)==v for p,v in pins.items()),"restoration")
    save("overlap298.json",result)


if __name__=="__main__":
    run()
