"""An inherited acquisition program and two write slots in the new input columns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from journal import HERE,check,digest,ident,source

check(source('../widening_the_reader/run.py')['../widening_the_reader/run.py']==
      '45ba5e9a44d6deebbf15714a6616d2bd172f6fc1590aa1accd64023ba626f0ad','Writer changed')
from CAT_CAS.active.birth_of_a_compass.self_expanding_compass.widening_the_reader import run as parent
w,live,torch,np = parent.w,parent.live,parent.torch,parent.np
import inquiry_core as old

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.manual_seed(70191)

SEED = 20261214
READER = '27c074027052a8c372851320c89c1ee568e93c3e22cd5c1c1129b1eb0d9fce53'
BEFORE = '81a00c4914a7a217b5190cf73d49972f5006e016495eea566a2c7ebb73244fab'
WIDTH = 64


def open_parent():
    check(digest(parent.Path(w.__file__).read_bytes())==parent.SOURCE,'Widening changed')
    a = live.read('revision.holo',parent.PIN,live.WEIGHTS)
    return w.WidenedAperture.widen_from_16(a['weights'],d_new=24,seed=SEED)


@torch.no_grad()
def old_code(model):
    from json import loads
    def earlier(name,pin):
        raw = (HERE.parent/name).read_bytes()
        check(digest(raw)==pin,'Wrong ancestor')
        return loads(raw)['geometry']['coordinates']
    anchor = earlier('learning_edits/edit3.holo',BEFORE)
    previous = earlier('learning_to_inquire/reader3.holo',READER)
    x = old.bank()[:old.WIDTH*3]
    base = old.readout(old.Aperture.reopen(anchor['weights']),x)
    z = (w.observe_legacy_view(model,x,0)-base)/old.UNIT
    check((z-z.round()).abs().max().item()<.005,'Lost earlier acquisition rule')
    recovered = z.round().int().view(3,-1).tolist()
    for code,event in zip(recovered,previous['events'],strict=True):
        check(ident(code)==event['emission'],'Changed rule')
        old.unpack(code)
    return recovered[-1][:4]


# The old and new channels have different input lengths. This slot has
# a version, up to thirteen bytes of instructions and a checksum.
def digits(stage,program):
    check(0<len(program)<=13 and all(type(x)==int and 0<=x<256 for x in program),'Bad instruction')
    buf = [stage,len(program),*program]+[0]*(13-len(program))
    buf.append(sum(buf)%256)
    return [x>>(2*i)&3 for x in buf for i in range(4)]


def unpack(stage,row):
    check(len(row)==WIDTH and all(x in range(4) for x in row),'Unreadable digit')
    vals = [sum(x<<(2*j) for j,x in enumerate(row[i:i+4])) for i in range(0,WIDTH,4)]
    if not any(vals):
        return None
    program = vals[2:2+vals[1]]
    check(row==digits(stage,program),'Damaged instruction')
    return program


def addresses():
    return [(v,w.random_phasors(WIDTH,24,807150+v)) for v in (0,1)]


def reopen(weights):
    net = w.WidenedAperture(d=24,heads=6).eval()
    check(set(weights)==set(net.state_dict()),'Extra channel')
    with torch.no_grad():
        for name,p in net.state_dict().items():
            raw = np.frombuffer(bytes.fromhex(weights[name]),dtype='<f8').copy()
            check(np.isfinite(raw).all() and raw.size==p.numel(),'Damaged parameters')
            p.copy_(torch.from_numpy(raw).view_as(p))
    check(net.export()==weights,'Reopening changed bytes')
    return net


def lock(model):
    out = {}
    for name,p in model.named_parameters():
        if '.attn.' in name and p.shape==(24,24):
            p = p[:,:16]
        out[name] = digest(p.detach().numpy().tobytes())
    return ident(out)


@torch.no_grad()
def programs(model,stage):
    base = open_parent()
    check(lock(model)==lock(base),'Old block moved')
    p = addresses()[:stage]
    if not p:
        return []
    diff = (parent.fresh_read(model,p)-parent.fresh_read(base,p))*3/live.UNIT
    check((diff-diff.round()).abs().max().item()<.005,'Unstable read')
    return [unpack(i+1,row) for i,row in enumerate(diff.round().int().view(-1,WIDTH).tolist())]


def store(model,stage,code):
    # This edit starts at the previous learned weights. The original
    # widened parent sets the zero of each differential readout.
    before = model.export()
    start = programs(model,stage-1)
    check(all(start),'Missing inherited program')
    base = open_parent()
    params = [p for p in model.parameters()]
    mask = []
    for n,p in model.named_parameters():
        m = torch.zeros_like(p,dtype=torch.bool)
        if '.attn.' in n and p.shape==(24,24):
            m[:,16:] = True
        mask.append(m.flatten())
    mask = torch.cat(mask)
    check(int(mask.sum())==1536,'Wrong update rights')
    addrs = addresses()[:stage]
    with torch.no_grad():
        target = parent.fresh_read(base,addrs)
        target += torch.tensor(sum([digits(i+1,c) for i,c in enumerate(start+[code])],[]),
                               dtype=torch.double)*live.UNIT/3
    residuals = []
    for _ in range(8):
        with torch.no_grad():
            residual = target-parent.fresh_read(model,addrs)
            err = residual.abs().max().item()
        residuals.append(err.hex())
        if err < 3e-12:
            break
        J = torch.cat([w.vmap_jacobian_wide(model,x,v) for v,x in addrs]).detach()[:,mask]
        gram = J@J.T
        step = torch.zeros(len(mask),dtype=torch.double)
        step[mask] = J.T@torch.linalg.solve(gram+torch.eye(len(gram),dtype=torch.double)*
                                             (gram.diag().mean()*1e-12),residual)
        with torch.no_grad():
            for p,t in zip(params,step.split([p.numel() for p in params]),strict=True):
                p.add_(t.view_as(p))
    cold = reopen(model.export())
    check(err<3e-12 and programs(cold,stage)==start+[code] and old_code(cold)==old_code(base),
          'New rule or old inquiry changed')
    check(programs(reopen(before),stage-1)==start and lock(cold)==lock(base),'Rollback failed')
    return dict(from_state=ident(before),to_state=ident(model.export()),lock=lock(cold),
                inherited=start,gradients=(len(residuals)-1)*len(target),residuals=residuals)


def archived_check(weights,table):
    import sys
    from itertools import product
    sys.path.insert(0,str(HERE.parent/'growing_rules'))
    import grow_planner as grow
    from plan_inquiry import Menu
    from trees import NATIVE
    check(NATIVE==old.WORDS==grow.WORDS and old_code(weights) in list(map(list,NATIVE)),
          'Earlier language mismatch')
    device = Menu(tuple((0,i) for i in range(len(table[0]))),
                  tuple((j,0,1,tuple(v)) for j,v in enumerate(table)),2)
    builder = grow.Builder(device,())
    report = []
    for width in (1,2):
        for size in (1,2):
            total = 0
            hits = 0
            for word in product(range(len(NATIVE)),repeat=size):
                result = builder.build((width,word))
                total += 1
                hits += int(result['success'])
            report.append([width,size,total,hits])
    return report
