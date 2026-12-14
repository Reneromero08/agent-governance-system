"""Write online control parameters in a third slot and preserve the previous two.

FRAME: bridge
CONSTRUCTION INPUTS: original 32-channel reader, development choice and integer law
VERIFICATION INPUTS: all existing programs, source hash, rollback and independent decoder
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from trust40 import require
from grade40 import MODEL
from reader40 import (w,torch,np,views,SEED,reopen,outputs,mask,vector,write,project,
                      extract,extend,ident,read,digits,live,rank,seal,load,sources)


def view():
    return w.random_phasors(64,32,SEED+3),3


@torch.no_grad()
def extra(net):
    return w.observe_wide_view(net,*view())


def decode_lag(net):
    z = (extra(net)-extra(extend(project(net))))*3/live.UNIT
    values = read(41,z.tolist())
    require(len(values)==7 and values[:2]==[1,1],"unsupported equation")
    return tuple(values[2:])


def verify(net,old,policy,journal):
    m = mask(net)
    require(project(net).export()==project(old).export() and extract(net)==policy,"legacy")
    x,y = vector(net),vector(old)
    require(torch.equal(x[~m],y[~m]),"forbidden weight")
    x[m] = torch.from_numpy(np.frombuffer(bytes.fromhex(journal),dtype="<f8").copy())
    reverted = reopen(net.export())
    write(reverted,x)
    require(reverted.export()==old.export(),"rollback")


def install(mode,calibration,policy):
    cal = load("calibration40.holo",calibration)
    require(cal["reader"]==MODEL and cal["inputs"]==sources(*cal["inputs"]),"training")
    law = cal["law"]
    payload = [law["p"],law["q"]]+cal["program"]
    old = reopen(load("reader40.holo",MODEL)["weights"])
    net = reopen(old.export())
    m = mask(net)
    origin = vector(old)[m]
    journal = origin.numpy().astype("<f8").tobytes().hex()
    goal = extra(extend(project(old)))+torch.tensor(digits(41,payload),dtype=torch.double)*live.UNIT/3
    target = torch.cat((outputs(old),goal))
    ranks,errors = [],[]
    for _ in range(12):
        gap = target-torch.cat((outputs(net),extra(net)))
        peak = float(gap.abs().max())
        errors.append(peak.hex())
        if peak<3e-12:
            break
        J = torch.cat([w.vmap_jacobian_wide(net,x,i).detach()[:,m] for x,i in views()+[view()]])
        ranks.append(rank(J))
        require(ranks[-1]==192,"insufficient rank")
        v = vector(net)
        v[m] += torch.linalg.lstsq(J,gap,driver="gels").solution
        write(net,v)
    else:
        raise ValueError("convergence")
    verify(net,old,policy,journal)
    require(list(decode_lag(net))==cal["program"],"program")
    evidence = dict(ranks=ranks,errors=errors,allowed=int(m.sum()),
                    changed=int((vector(net)[m]!=origin).sum()),retained=41)
    print("extension",payload,evidence,flush=True)
    return seal("reader41.holo",mode,dict(stage=41,parent=MODEL,calibration=calibration,
        weights=net.export(),state=ident(net.export()),journal=journal,evidence=evidence,
        inputs=sources("slot40.py")))


def recover_lag(pin,policy):
    receipt = load("reader41.holo",pin)
    require(receipt["parent"]==MODEL and receipt["inputs"]==sources("slot40.py"),"slot")
    cal = load("calibration40.holo",receipt["calibration"])
    require(cal["inputs"]==sources(*cal["inputs"]) and cal["reader"]==MODEL,"schedule")
    old = reopen(load("reader40.holo",MODEL)["weights"])
    child = reopen(receipt["weights"])
    require(ident(child.export())==receipt["state"],"state")
    verify(child,old,policy,receipt["journal"])
    params = decode_lag(child)
    require(list(params)==cal["program"],"online plan")
    return params,tuple(cal["trials"]["2"][0][1])
