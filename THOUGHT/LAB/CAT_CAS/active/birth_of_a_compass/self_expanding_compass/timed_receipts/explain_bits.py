"""Post hoc, recover the linear contrasts in the chosen counter bits and check them on the entire development family.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from choose_time import ROOT,digest,ident,cli,pack,save,open_record,queue,check
from required_bits import REVISION
from check_time import TreeMeter,boolean,stream,time_trace


def describe(row):
    r = row["rank"]
    n = 4**r
    meter = TreeMeter(r)
    nodes = stream(meter.tree)
    probes = []
    for m,d,k in row["policies"]["repaired"]:
        terms = queue(r)[m]
        trace = time_trace(meter,nodes,boolean(r,terms))
        values = ((trace[d]>>k)&1).tolist()
        baseline = values[0]
        mask = sum((values[1<<i]^baseline)<<i for i in range(2*r))
        check(all((baseline^((w&mask).bit_count()%2))==values[w] for w in range(n)),
              "Nonlinear on a composite origin")
        probes.append(dict(job=m,terms=terms,depth=d,bit=k,constant=baseline,mask=mask,
                           prices=sorted(set(trace[d].tolist())),observations=ident(values)))
    def kernel(prefix):
        return [u for u in range(n) if all((u&p["mask"]).bit_count()%2==0 for p in prefix)]
    residual = [kernel(probes[:i+1]) for i in range(len(probes))]
    check(residual[-1]==meter.class_for[0],"Insufficient contrasts")
    print("Contrasts",r,[(x["mask"],x["constant"]) for x in probes],flush=True)
    return dict(rank=r,probes=probes,kernels=residual)


def run(write,pin):
    body = open_record((ROOT/"revised.holo").read_bytes(),pin,REVISION)
    results = [describe(row) for row in body["blocks"]]
    save("contrasts.json",pack(dict(reader=pin,results=results,
                                    source=digest((ROOT/"explain_bits.py").read_bytes())))+b"\n",write)


if __name__=="__main__":
    run(*cli(1))
