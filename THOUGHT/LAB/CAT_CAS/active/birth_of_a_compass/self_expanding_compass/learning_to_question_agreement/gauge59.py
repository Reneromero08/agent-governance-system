"""Post-grade diagnostics on frozen weights. Change only reversible in-memory copies.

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
from source59 import HERE,PARENT,pin,require,base,fetch,seal
from nineteenth59 import m,w,torch,prior,mask,reopen,vector,jac,watch,locks
from run59 import READER


def gauges(block):
    # Rows of Q,K,V in the last head, and matching input columns of O.
    # Each row factor is applied to BOTH real and imaginary components.
    for i in range(8):
        d = torch.zeros_like(block)
        if i<4:
            d[:2,28+i] = 1
            d[2:4,28+i] = -1
        else:
            d[4:6,24+i] = 1
            d[6:,:,i-4] = -1
        yield d


def columns(net):
    fields = [name.split(".")[-2] for name,_ in net.named_parameters() if ".attn." in name]
    require(fields==["qr","qi","kr","ki","vr","vi","or_","oi"],"matrix order")
    attn = net.core.layers[0]["attn"]
    require(attn.H==8 and attn.dh==4 and attn.merge_mode=="concat","heads")
    for _,a in attn.named_parameters():
        require(not a[28:,:28].count_nonzero(),"head has external inputs")
    return vector(net)[mask(net)].reshape(8,32,4)


def overlay(net,block):
    v = vector(net)
    v[mask(net)] = block.flatten()
    m.write(net,v)


def anchor(block,sites,scale=.125,imag=True):
    out = block.clone()
    for i in sites:
        out[4*(i//4)+int(imag),28+i%4,i%4] += scale
    return out


def rank_test(net,old,ids,block,basis):
    locked = torch.cat([jac(net,old),watch(net,ids,True)])
    gauge = (basis*block).flatten(1).T
    gauge = gauge/gauge.norm(dim=0)
    residual = float((locked@gauge).abs().max())
    require(m.rank(gauge)==8 and m.rank(locked)==len(locked)==1016 and residual<1e-12,"kernel")
    report = {}
    x = prior.prompts()
    def test(name,u,rotation=1.,roll=0):
        copy = reopen(net.export())
        overlay(copy,u)
        a = w.vmap_jacobian_wide(copy,x,0,rotation).detach()[:,mask(copy)]
        if roll:
            j = a.reshape(-1,8,32,4)
            for b in (1,5):
                j[:,b,28:] = j[:,b,28:].roll(-roll,1)
        whole = torch.cat([locked,a])
        sv = torch.linalg.svdvals(whole)
        r = int((sv>1.e-10).sum())
        require(r-1016==m.rank(a@gauge),"lift")
        report[name] = [r,float(sv[r-1]).hex(),float(sv[-1]).hex()]
    test("output_quarter_turn",block,1j)
    mixed = block.clone()
    for b in (1,5):
        mixed[b,28:] = block[b,28:].roll(1,0)
    test("cycle_imaginary_rows",mixed,roll=1)
    test("q",anchor(block,range(4)))
    test("v",anchor(block,range(4,8)))
    test("imag",anchor(block,range(8)))
    test("real",anchor(block,range(8),imag=False))
    test("conjugate",anchor(block,range(8),-.125))
    require([x[0] for x in report.values()]==[1016,1022,1020,1020,1024,1024,1024],"rank")
    return residual.hex(),report


def rotate(block):
    # A shared quarter turn on Q,K, and opposite turns on V,O.
    u = block.clone()
    for j in (0,2,4,6):
        c = -1 if j==6 else 1
        s = slice(None) if j==6 else slice(28,None)
        u[j,s],u[j+1,s] = -c*block[j+1,s],c*block[j,s]
    return u


@torch.no_grad()
def memory(net,old,ids,block,basis):
    copy = reopen(net.export())
    x = prior.prompts()
    unseen = torch.cat([w.random_phasors(64,32,59729),w.random_phasors(64,32,59730)],dim=1)
    def output(u,probes=x):
        overlay(copy,u)
        return w.observe_wide_view(copy,probes).detach()
    def readings(u):
        overlay(copy,u)
        return torch.cat([locks(copy,old),watch(copy,ids)])
    def flip(k):
        v = torch.tensor([1-2*((k>>i)&1) for i in range(8)],dtype=block.dtype)
        return 1+torch.einsum("i,ijkl->jkl",v-1,basis.abs())
    def peak(x):
        return float(x.abs().max())
    original = readings(block)
    baseline = output(block)
    hidden = output(block,unseen)
    turn = rotate(block)
    delta = peak(output(turn)-baseline)
    cut = peak(readings(turn)-original)
    require(delta<1e-12 and cut>1e-6,"relative phase")
    # Select addresses on the parent without seeing any encoded state.
    # A sign reversal of a coordinate negates the calibrated reference
    # at that site when pulled back to the original weights.
    selection = []
    refs = []
    for j in range(8):
        plus = output(anchor(block,[j]))
        minus = output(anchor(block,[j],-.125))
        i = int((plus-minus).abs().argmax())
        selection.append(i)
        refs.append((float(plus[i]),float(minus[i])))
    margin = min(abs(a-b)/2 for a,b in refs)
    require(margin>1e-7,"calibration")
    # Native export/reopen for every word. The decoder has only the
    # calibration table and eight scalar outputs from the copy.
    drift = signal_error = plain = 0.
    locked_cases = 0
    versions = set()
    for payload in range(256):
        code = flip(payload)
        overlay(copy,block*code)
        image = copy.export()
        versions.add(m.ident(image))
        restored = reopen(image)
        u = columns(restored)
        require(m.project(restored).export()==m.project(net).export(),"projection")
        plain = max(plain,peak(output(u)-baseline),peak(output(u,unseen)-hidden))
        if payload.bit_count() in (0,1,7,8):
            drift = max(drift,peak(readings(u)-original))
            locked_cases += 1
        decoded = 0
        for j,(i,(a,b)) in enumerate(zip(selection,refs,strict=True)):
            y = float(output(anchor(u,[j]),x[i:i+1])[0])
            bit = int(abs(y-b)<abs(y-a))
            signal_error = max(signal_error,min(abs(y-b),abs(y-a)))
            decoded |= bit<<j
        require(decoded==payload and restored.export()==image,"lookup")
        overlay(restored,u*flip(decoded))
        require(restored.export()==net.export(),"rollback")
    require(len(versions)==256 and max(drift,plain)<1e-12 and signal_error<margin/100,"alias")
    return dict(words=len(versions),prompts=selection,calibration=[[a.hex(),b.hex()] for a,b in refs],
                margin=margin.hex(),error=signal_error.hex(),ordinary=plain.hex(),
                retention=drift.hex(),checks=locked_cases,quarter=delta.hex(),masked=cut.hex())


def run(mode):
    data,key = fetch("reader59")
    prev,parent = base.fetch("reader58")
    require(key==READER and parent==data["source"],"lineage")
    wr = data["writer"]
    args = reopen(wr["weights"]),prev["writer"],wr["addresses"]
    block = columns(args[0])
    basis = torch.stack(list(gauges(block)))
    residual,spectrum = rank_test(*args,block,basis)
    print("gauge",float.fromhex(residual),{k:v[0] for k,v in spectrum.items()},flush=True)
    report = memory(*args,block,basis)
    require(args[0].export()==wr["weights"],"original")
    print("phase",{k:float.fromhex(v) if isinstance(v,str) else v
                   for k,v in report.items() if k!="calibration"},flush=True)
    seal("gauge59",dict(reader=key,parent=parent,residual=residual,spectrum=spectrum,
         report=report,code=[pin(HERE/"gauge59.py"),pin(PARENT/"eighteenth58.py"),
                             pin(HERE/"nineteenth59.py")]),mode)


if __name__=="__main__":
    run(sys.argv[1])
