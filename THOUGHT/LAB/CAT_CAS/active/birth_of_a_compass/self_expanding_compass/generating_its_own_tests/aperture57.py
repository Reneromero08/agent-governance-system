"""Test new directions, finite differences, cyclic decoding and exact restoration.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from seventeenth57 import (base,fetch,reopen,require,m,mask,positions,vector,prior_rows,
                          torch,probe,prompts,protect,cut,w,digits,seal,HERE,pin)
import sys
import struct


def peak(a):
    return float(a.abs().max())


def test(mode):
    old,parent = base.fetch("reader56")
    new,tag = fetch("reader57")
    previous = old["writer"]
    written = new["writer"]
    net = reopen(previous["weights"])
    after = reopen(written["weights"])
    original = net.export()
    allowed = mask(net)
    addr = previous["addresses"]
    locked = prior_rows(net,addr)
    target = protect(net,addr)
    shift = [w.vmap_jacobian_wide(net,prompts(),k).detach()[:,allowed] for k in range(32)]
    ordinary = m.rank(torch.cat([locked,*shift]))
    extended = []
    x = w.random_phasors(192,32,m.SEED+17).reshape(64,6,32)
    for n in range(1,5):
        for phase in (1,1j):
            for k in range(4):
                extended.append(w.vmap_jacobian_wide(net,x[:,:n,:],k,phase).detach()[:,allowed])
    large = m.rank(torch.cat([locked,*shift,*extended]))
    address = written["addresses"]
    j = address["probes"][0]
    require(len(address["probes"])==1 and j==9,"instrument")
    rows = address["indices"]
    options = [probe(net,k,True) for k in range(10)]
    jac = options[j]
    blocked = cut(j)
    require(not jac[:,blocked].count_nonzero() and peak(options[0]-shift[0])==0,"chain")
    combined = m.rank(torch.cat([locked,*options]))
    matrix = torch.cat([locked,jac[rows]])
    s = torch.linalg.svdvals(matrix)
    require(m.rank(locked)==952 and ordinary==large==960 and len(s)==980
            and float(s.min())>1e-10,"rank")
    # Directional derivatives on and off the suppressed columns. Also
    # reobserve the ordinary state to catch a leaked temporary cut.
    errors = []
    rng = torch.Generator().manual_seed(5757)
    theta = vector(net)
    steady = probe(net,0)
    for kind in ("cut","live","both"):
        for _ in range(3):
            y = torch.randn(1024,dtype=theta.dtype,generator=rng)
            if kind=="cut":
                y[~blocked] = 0.
            elif kind=="live":
                y[blocked] = 0.
            y /= y.norm()
            h = 1.e-5
            def shifted(k):
                fresh = reopen(original)
                a = theta.clone()
                a[allowed] += k*y
                m.write(fresh,a)
                return probe(fresh,j)
            diff = (shifted(h)-shifted(-h))/(2*h)
            err = peak(diff-jac@y)
            require(err<1e-8 and (kind!="cut" or (err==0. and peak(diff)==0.)),"difference")
            errors.append(err.hex())
    require(net.export()==original and torch.equal(steady,probe(net,0))
            and torch.equal(probe(net,j,True),jac),"escaped intervention")
    # Read without rounding modulo the cycle in the writer. Check all
    # valid digit residues by their distance from a multiple of four.
    origin = probe(m.extend(m.project(after)),j)[rows]
    seen = probe(after,j)[rows]
    first = probe(net,j)[rows]
    data = fetch("school57")[0]["study"]["program"]
    places = positions(len(data))
    codes = [digits(57,data)[u] for u in places]
    step = m.live.UNIT/3
    independent = []
    for value in (seen-origin).tolist():
        gap,digit = min((abs((value/step-i+2)%4-2),i) for i in range(4))
        require(gap<.005,"read")
        independent.append(digit)
    require(independent==codes and peak(protect(after,addr)-target)<3.e-12,"payload")
    plain = origin+torch.tensor(codes,dtype=seen.dtype)*step
    require(peak(first-seen)<=2*step+3.e-12,"movement")
    oldvalues = torch.tensor(struct.unpack("<1024d",bytes.fromhex(written["journal"])),
                             dtype=theta.dtype)
    restored = reopen(written["weights"])
    z = vector(restored)
    require(torch.equal(z[~allowed],theta[~allowed]) and torch.equal(oldvalues,theta[allowed]),
            "unauthorized change")
    z[allowed] = oldvalues
    m.write(restored,z)
    require(restored.export()==original,"restore")
    result = dict(parent=parent,reader=tag,code=pin(HERE/"aperture57.py"),
                  blocks=int(blocked.sum()),ordinary=ordinary,extended=large,all_masks=combined,
                  minimum=float(s[-1]).hex(),condition=float(s[0]/s[-1]).hex(),
                  finite=errors,naive=peak(first-plain).hex(),move=peak(first-seen).hex(),
                  inherited=peak(protect(after,addr)-target).hex(),
                  weight_delta=peak(vector(after)-theta).hex(),rows=len(s))
    print({k:float.fromhex(v) if isinstance(v,str) and v.startswith("0x") else v
           for k,v in result.items()},flush=True)
    seal("aperture57",result,mode)


if __name__=="__main__":
    test(sys.argv[1])
