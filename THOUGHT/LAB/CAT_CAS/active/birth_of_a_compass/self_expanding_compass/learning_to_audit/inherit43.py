"""Keep the failed rule in the fourth view while testing a fifth-view amendment.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from bank43 import m,w,torch,mask,vector,reopen,extra,peek,view,fourth,digits,read,verify,decode_lag
from books43 import require


def fifth():
    return w.random_phasors(64,32,m.SEED+5),5


@torch.no_grad()
def output(net):
    return w.observe_wide_view(net,*fifth())


def read_slot(net,number,response):
    return tuple(read(number,((response(net)-response(m.extend(m.project(net))))*3/m.live.UNIT).tolist()))


def inherit(parent,program,policy,params):
    base = reopen(parent["weights"])
    net = reopen(base.export())
    enabled = mask(net)
    original = vector(base)[enabled]
    def keep(x):
        return torch.cat((m.outputs(x),extra(x),peek(x)))
    values = torch.tensor(digits(44,list(program)),dtype=torch.double)*m.live.UNIT/3
    target = torch.cat((keep(base),output(m.extend(m.project(base)))+values))
    ranks = []
    for _ in range(12):
        gap = target-torch.cat((keep(net),output(net)))
        if float(gap.abs().max())<3e-12:
            break
        jac = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,enabled]
                         for x,i in m.views()+[view(),fourth(),fifth()]])
        ranks.append(m.rank(jac))
        require(ranks[-1]==320,"fifth view not writable")
        v = vector(net)
        v[enabled] += torch.linalg.lstsq(jac,gap,driver="gels").solution
        m.write(net,v)
    else:
        raise ValueError("write")
    obj = dict(parent=parent["state"],state=m.ident(net.export()),weights=net.export(),
               ranks=ranks,journal=original.numpy().astype("<f8").tobytes().hex(),
               changed=int((vector(net)[enabled]!=original).sum()))
    require(reload(parent,obj,policy,params)[1]==tuple(program),"round trip")
    return obj


def reload(parent,obj,policy,params):
    old,net = reopen(parent["weights"]),reopen(obj["weights"])
    require(obj["parent"]==m.ident(old.export()) and obj["state"]==m.ident(net.export()),"weight pin")
    verify(net,old,policy,obj["journal"])
    require(decode_lag(net)==params,"lost third view")
    inherited = read_slot(net,43,peek)
    require(inherited==read_slot(old,43,peek),"lost fourth view")
    candidate = read_slot(net,44,output)
    require(len(candidate)==4 and 2<=candidate[0]<=24 and 0<=candidate[1]<=96 and
            1<=candidate[2]<=62 and candidate[3] in (0,1),"bad fifth instruction")
    return inherited,candidate
