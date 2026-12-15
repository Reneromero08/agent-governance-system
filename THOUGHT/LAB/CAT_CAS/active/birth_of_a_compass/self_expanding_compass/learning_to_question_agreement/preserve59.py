"""Exhaust all eight-sign words under the inherited readouts and wrong references.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
import sys
from gauge59 import (m,w,torch,base,fetch,reopen,columns,locks,watch,overlay,anchor,
                     HERE,require,prior,pin,seal,READER)


@torch.no_grad()
def sweep(mode):
    result,sha = fetch("gauge59")
    data,ref = fetch("reader59")
    old,parent = base.fetch("reader58")
    require(ref==READER==result["reader"] and parent==result["parent"]
            and pin(HERE/"gauge59.py")==result["code"][0],"binding")
    source = data["writer"]
    net = reopen(source["weights"])
    probe = reopen(source["weights"])
    block = columns(net)
    x = prior.prompts()
    calibration = result["report"]
    refs = [[float.fromhex(v) for v in pair] for pair in calibration["calibration"]]
    sites = calibration["prompts"]
    def read_all():
        return torch.cat([locks(net,old["writer"]),watch(net,source["addresses"])])
    def decode(u,strength):
        decoded = 0
        for j,(t,(a,b)) in enumerate(zip(sites,refs,strict=True)):
            overlay(probe,anchor(u,[j],strength))
            y = float(w.observe_wide_view(probe,x[t:t+1])[0])
            decoded |= int(abs(y-b)<abs(y-a))<<j
        return decoded
    original = read_all()
    require(len(original)==1016,"incomplete lock set")
    no_reference = set()
    maximum = 0.
    for k in range(256):
        # Independently construct the word by negating physical matrix slices.
        u = block.clone()
        for j in range(4):
            if k>>j&1:
                u[:4,28+j] *= -1
            if k>>(4+j)&1:
                u[4:6,28+j] *= -1
                u[6:,:,j] *= -1
        overlay(net,u)
        cold = reopen(net.export())
        u = columns(cold)
        maximum = max(maximum,float((read_all()-original).abs().max()))
        require(decode(u,.125)==k and decode(u,-.125)==255-k,"orientation")
        no_reference.add(decode(u,0.))
        if (k+1)%64==0:
            print("full locks",k+1,maximum,flush=True)
    require(len(no_reference)==1 and maximum<3e-12,"collapse")
    require(reopen(source["weights"]).export()==source["weights"],"state")
    seal("preserve59",dict(gauge=sha,reader=ref,code=pin(HERE/"preserve59.py"),words=256,
        checks=256*len(original),maximum=maximum.hex(),reversed=256,zero=sorted(no_reference)),mode)


if __name__=="__main__":
    sweep(sys.argv[1])
