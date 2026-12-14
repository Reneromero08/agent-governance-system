"""Pool as many consecutive responses as measured rank requires.

FRAME: bridge
CONSTRUCTION INPUTS: neural weights, old commitments, learnt probe and new instruction
VERIFICATION INPUTS: old probes, retained tasks, protected response error and independent cold audit
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from evidence import check,ident
from extend_writer import locked,projection,retained,digits,widen,torch,w,live,rights,rank,decode
from horizon_writer import banks,programs,recover,undo,response
from revise_writer import measure,rows


def pooled(net,views):
    return response(net,views).view(-1,64).mean(dim=0)


def decode_all(net,count):
    views = banks(35+count)[13:]
    base = widen(projection(net))
    row = (pooled(net,views)-pooled(base,views))*3/live.UNIT
    return programs(net,35)+[decode(36,row.tolist())]


def install(original,reader,program):
    net = recover(original.export())
    mask = rights(net)
    old = torch.cat([p.detach().flatten() for p in net.parameters()])[mask]
    check(len(reader)==36 and len(old)==896,'Unexpected writer')
    journal = old.numpy().astype('<f8').tobytes().hex()
    views = banks(35)
    previous = response(original,views)
    raw = digits(36,program)
    tests = [measure(36,raw,reader[34])]
    keep = list(range(640))
    for j,row in enumerate(rows(original,35)[10:],33):
        tests.append(measure(j,row,reader[34]))
        keep.extend(64*(j-23)+i for i in tests[-1]['observed'])
    want = [len(previous)+i for i in tests[0]['observed']]
    select = keep+want
    check(len(select)<=len(old),'More commitments than writable weights')

    def gradients(bank):
        return torch.stack([w.vmap_jacobian_wide(net,x,v).detach()[:,mask] for x,v in bank])
    def combine(front,extra):
        return torch.cat((front,extra.mean(dim=0)))[select]
    front = gradients(views).flatten(0,1)
    diagnosis = []
    check(rank(front[keep])==len(keep),'Old columns dependent')
    # At most one additional view per requested scalar before declaring failure.
    for count in range(1,len(want)+1):
        extra = banks(35+count)[len(views):]
        j = combine(front,gradients(extra))
        available = rank(j)
        diagnosis.append([count,len(select),available])
        if available==len(select):
            break
    else:
        raise ValueError('No sufficient response pool')
    print('rank',diagnosis,flush=True)
    goal = pooled(widen(projection(original)),extra)+torch.tensor(raw,dtype=torch.double)*live.UNIT/3
    target = torch.cat((previous,goal))[select]
    log = []
    for i in range(10):
        error = target-torch.cat((response(net,views),pooled(net,extra)))[select]
        peak = float(error.abs().max())
        log.append(peak.hex())
        if peak<3.e-12:
            break
        if i:
            j = combine(gradients(views).flatten(0,1),gradients(extra))
            check(rank(j)==len(select),'Lost independent responses')
        delta = torch.zeros(len(mask),dtype=torch.double)
        delta[mask] = torch.linalg.lstsq(j,error,driver='gels').solution
        with torch.no_grad():
            for p,d in zip(net.parameters(),delta.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(d.view_as(p))
    else:
        raise ValueError('Failed pooled write')
    change = (response(net,views)-previous).abs()
    idle = sorted(set(range(len(change)))-set(keep))
    check(locked(net)==locked(original) and undo(net,journal).export()==original.export()
          and decode_all(net,count)==reader+[program],'Read or rollback failure')
    report = dict(retained=retained(projection(original),net),protected=keep,tests=tests,rank=diagnosis,
                  peak=float(change[keep].max()).hex(),inactive=idle,steps=log,views=count,
                  movement=[float(q).hex() for q in change[idle]],owner=locked(net),
                  old=ident(original.export()),state=ident(net.export()),journal=ident(journal),
                  allowed=len(old),changed=int((old!=torch.cat(
                    [p.detach().flatten() for p in net.parameters()])[mask]).sum()))
    print('written',program,report['peak'],report['retained'],flush=True)
    return net,journal,report
