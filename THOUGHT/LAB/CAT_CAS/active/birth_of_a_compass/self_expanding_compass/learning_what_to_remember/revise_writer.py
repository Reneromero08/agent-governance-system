"""Adapt the weight-writing constraints only after a replayable rank failure.

FRAME: bridge
CONSTRUCTION INPUTS: frozen neural reader, protected prefix, probe program and proposed instruction
VERIFICATION INPUTS: previous programs, held readings, rank, post-write readout and exact rollback
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from evidence import check,ident
from extend_writer import locked,projection,retained,digits,widen,torch,w,live,rights,rank,decode
from horizon_writer import banks,programs,recover,undo,response
from support_probe import learn,intervene,indices


def rows(net,stage):
    views = banks(stage)
    x = response(net,views)-response(widen(projection(net)),views)
    return (x*3/live.UNIT).reshape(-1,64).tolist()


def train(net,reader):
    old = rows(net,33)
    check(len(reader)==34 and len(old)==11,'Unexpected starting point')
    tests = []
    samples = []
    for i,row in enumerate(old[:-1],23):
        check(decode(i,row)==reader[i],'Incorrect historical readout')
        support,log = intervene(decode,i,row,[0]*3,'singleton')
        samples.append((len(row),support))
        tests.append(dict(view=i,log=log,support=support))
    code,learning = learn(samples)
    return code,dict(tests=tests,learning=learning)


def measure(stage,row,code):
    masks = []
    logs = {}
    for arm in ('learned','singleton','binary','double'):
        mask,seq = intervene(decode,stage,row,code,arm)
        masks.append(mask)
        logs[arm] = seq
    check(len(set(masks))==1,'Probe mismatch')
    return dict(stage=stage,observed=indices(masks[0]),traces=logs)


def install(original,reader,program,controller,protected):
    stage = len(reader)
    views = banks(stage)
    net = recover(original.export())
    allowed = rights(net)
    check(allowed.sum().item()==896 and protected==640,'Unexpected rights')
    old = torch.cat([p.detach().flatten() for p in original.parameters()])[allowed]
    journal = old.numpy().astype('<f8').tobytes().hex()
    previous = response(original,views[:-1])
    goal = response(widen(projection(original)),views[-1:])
    raw = [float(x) for x in digits(stage,program)]
    goal += torch.tensor(raw,dtype=torch.double)*live.UNIT/3
    target = torch.cat((previous,goal))
    history = []
    tests = []
    for iteration in range(10):
        error = target-response(net,views)
        if iteration and float(error[keep].abs().max())<3.e-12:
            history.append(float(error[keep].abs().max()).hex())
            break
        jac = torch.cat([w.vmap_jacobian_wide(net,x,v).detach()[:,allowed] for x,v in views])
        if iteration==0:
            # Start with the inherited demands. The second branch is
            # allowed to waive unpromised outputs, never the old prefix.
            total = rank(jac)
            prior = rank(jac[:len(previous)])
            check(total<len(target) and prior<len(previous),'No inherited rank obstruction')
            tests = [measure(stage,raw,controller)]
            wants = [len(previous)+i for i in tests[0]['observed']]
            former = list(range(len(previous)))+wants
            naive = rank(jac[former])
            check(naive<len(former),'Existing writer sufficient')
            keep = list(range(protected))
            for j,row in enumerate(rows(original,stage-1)[protected//64:],protected//64+23):
                trial = measure(j,row,controller)
                tests.append(trial)
                keep += [64*(j-23)+i for i in trial['observed']]
            keep += wants
            diagnosis = dict(all=[len(target),total],prior=[len(previous),prior],
                             inherited=[len(former),naive],selected=[len(keep),rank(jac[keep])])
            print('rank tests',diagnosis,'probes',
                  [[e['stage'],{k:len(v) for k,v in e['traces'].items()}] for e in tests],flush=True)
        history.append(float(error[keep].abs().max()).hex())
        j = jac[keep]
        check(rank(j)==len(keep),'Insufficient independent directions')
        delta = torch.zeros(len(allowed),dtype=torch.double)
        delta[allowed] = torch.linalg.lstsq(j,error[keep],driver='gels').solution
        with torch.no_grad():
            for p,d in zip(net.parameters(),delta.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(d.view_as(p))
    check(float.fromhex(history[-1])<3.e-12,'No convergence')
    changed = (response(net,views[:-1])-previous).abs()
    old_keep = [j for j in keep if j<len(previous)]
    inactive = sorted(set(range(len(previous)))-set(old_keep))
    check(len(old_keep)>=protected and float(changed[old_keep].max())<3.e-12,'Moved old response')
    check(locked(net)==locked(original) and undo(net,journal).export()==original.export()
          and programs(net,stage)==reader+[program],'Write did not survive')
    report = dict(retained=retained(projection(original),net),protected=old_keep,
                  peak=float(changed[old_keep].max()).hex(),inactive=inactive,
                  movement=[float(q).hex() for q in changed[inactive]],tests=tests,
                  rank=diagnosis,steps=history,owner=locked(net),old=ident(original.export()),
                  state=ident(net.export()),journal=ident(journal),size=len(allowed),
                  allowed=int(allowed.sum()),changed=int((old!=torch.cat(
                    [p.detach().flatten() for p in net.parameters()])[allowed]).sum()))
    return net,journal,report
