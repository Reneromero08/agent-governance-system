"""Test new directions, finite differences, cyclic decoding and exact restoration.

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
from eighteenth58 import (base,fetch,reopen,require,m,mask,positions,vector,prior_rows,
                          torch,probe,prompts,protect,cut,w,digits,seal,HERE,pin)
import sys
import struct


def peak(a):
    return float(a.abs().max())


def test(mode):
    old,parent = base.fetch("reader57")
    new,tag = fetch("reader58")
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
    x = w.random_phasors(192,32,m.SEED+18).reshape(64,6,32)
    for n in range(1,5):
        for phase in (1,1j):
            for k in range(4):
                extended.append(w.vmap_jacobian_wide(net,x[:,:n,:],k,phase).detach()[:,allowed])
    large = m.rank(torch.cat([locked,*shift,*extended]))
    address = written["addresses"]
    ids,rows = address["probes"],address["indices"]
    require(len(ids)==3 and set(r//64 for r in rows)=={0,1,2},"instruments")
    options = [probe(net,k,True) for k in range(14)]
    combined = m.rank(torch.cat([locked,*options]))
    matrix = torch.cat([locked,torch.cat([options[i] for i in ids])[rows]])
    s = torch.linalg.svdvals(matrix)
    require(m.rank(locked)==980 and len(s)==1008 and float(s.min())>1e-10,"rank")
    errors = []
    rng = torch.Generator().manual_seed(5858)
    theta = vector(net)
    steady = probe(net,0)
    require(peak(options[0]-shift[0])==0,"raw observation")
    for j in ids:
        blocked = cut(j)
        jac = options[j]
        require(not jac[:,blocked].count_nonzero(),"chain")
        for kind in ("cut","live","both"):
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
    def collect(model):
        values = {j:probe(model,j) for j in ids}
        return torch.stack([values[ids[r//64]][r%64] for r in rows])
    origin = collect(m.extend(m.project(after)))
    seen,first = collect(after),collect(net)
    child = torch.cat([prior_rows(after,addr),torch.cat([probe(after,j,True) for j in ids])[rows]])
    rank_after = m.rank(child)
    require(rank_after==1008,"postwrite row loss")
    # Post-write reserve with these measurement types and the old tangent locks.
    additions = [probe(after,j,True) for j in range(14)]
    reserve = m.rank(torch.cat([child,*additions]))-rank_after
    data = fetch("school58")[0]["study"]["program"]
    places = positions(len(data))
    codes = [digits(58,data)[u] for u in places]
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
    result = dict(parent=parent,reader=tag,code=pin(HERE/"aperture58.py"),
                  blocks=[int(cut(k).sum()) for k in ids],reserve=reserve,ordinary=ordinary,extended=large,all_masks=combined,
                  minimum=float(s[-1]).hex(),condition=float(s[0]/s[-1]).hex(),
                  finite=errors,naive=peak(first-plain).hex(),move=peak(first-seen).hex(),
                  inherited=peak(protect(after,addr)-target).hex(),
                  weight_delta=peak(vector(after)-theta).hex(),rows=len(s))
    print({k:float.fromhex(v) if isinstance(v,str) and v.startswith("0x") else v
           for k,v in result.items()},flush=True)
    seal("aperture58",result,mode)


if __name__=="__main__":
    test(sys.argv[1])
