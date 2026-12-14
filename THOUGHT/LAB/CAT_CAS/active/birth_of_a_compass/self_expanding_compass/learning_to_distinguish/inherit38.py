"""Install the discovered program into a reversible child of Reader 37.

FRAME: bridge
CONSTRUCTION INPUTS: inherited program bank, measured gradients and a two-byte instruction
VERIFICATION INPUTS: parent reconstruction, all earlier decoders and weight checksums
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
import json
from history38 import HERE, PREV, require
from sensor import language
from evaluate_ops import MODEL, frozen
from installation import (torch, w, rights, locked, cold, address, digits, banks, response,
                          projection, widen, live, rank, read, recover, undo, unseal, take,
                          TRAIN, digest, ident, pack, envelope, transition, open_record)


def source(*names):
    return {s: digest((HERE/s).read_bytes()) for s in names}


def seal(name, mode, obj):
    content = json.loads(pack(obj))
    kind = "compass.distinguish."+name
    raw = envelope(kind, content,
        [transition({}, content, "refine an observation after contradictory replies", 0)],
        "keep acquired program, checked replies and rollback data")
    dest = HERE/name
    if mode=="record" and not dest.exists():
        with dest.open("xb") as out:
            out.write(raw)
    require(dest.read_bytes()==raw and open_record(raw,digest(raw),kind)==content, name)
    print(name, digest(raw), len(raw), flush=True)
    return digest(raw)


def reopen(name, pin):
    return open_record((HERE/name).read_bytes(), pin, "compass.distinguish."+name)


def parent():
    expected = frozen()
    saved = unseal("reader37.holo", MODEL)
    net = recover(saved["weights"])
    programs = cold(net, saved["pool"])
    require(saved["pool"]==7 and len(programs)==38 and programs[-1]==expected, "base")
    return net, programs


def encode(program):
    return list(list(language()).index(tuple(program)).to_bytes(2, "little"))


def extract(net, n):
    # The old read has its own independent decoders and response groups.
    extra = banks(44+n)[22:]
    base = widen(projection(net))
    x = (response(net, extra)-response(base, extra))*3/live.UNIT
    payload = read(38, x.reshape(n, 64).mean(dim=0).tolist())
    k = int.from_bytes(bytes(payload), "little")
    code = list(language())[k]
    require(encode(code)==payload, "noncanonical instruction")
    return cold(net, 7), code


def install(original, programs, code):
    net = recover(original.export())
    mask = rights(net)
    old = take("discover36.holo", TRAIN)["event"]["write"]["protected"]
    keep = old + [index*64+i for index in (13, 14)
                  for i in address(index+23, len(programs[index+23]))]
    payload = encode(code)
    want = address(38, len(payload))
    require(int(mask.sum())==896 and len(keep)==784, "old rights")

    def writable():
        return torch.cat([p.detach().flatten() for p in net.parameters()])[mask]

    start = writable()
    journal = start.numpy().astype("<f8").tobytes().hex()
    front = banks(44)

    def fold(x):
        return torch.cat((x[:13],x[13:15].mean(dim=0,keepdim=True),
                          x[15:22].mean(dim=0,keepdim=True))).flatten(0,1)[keep]

    def commitments(model):
        return fold(response(model,front).reshape(-1,64))

    def pool(model):
        return response(model,extra).reshape(-1,64).mean(dim=0)[want]

    def gradients(views):
        return torch.stack([w.vmap_jacobian_wide(net,x,v).detach()[:,mask] for x,v in views])

    fixed = fold(gradients(front))
    require(rank(fixed)==len(fixed), "lost rank")
    ranks, blocks = [], []
    for v in banks(44+len(want))[22:]:
        blocks.append(gradients([v])[0][want])
        J = torch.cat((fixed,torch.stack(blocks).mean(dim=0)))
        ranks.append(rank(J))
        if ranks[-1]==len(J):
            break
    require(ranks[-1]==len(J), "insufficient rank")
    extra = banks(44+len(ranks))[22:]
    target = pool(widen(projection(original)))
    target += torch.tensor(digits(38,payload),dtype=torch.double)[want]*live.UNIT/3
    goal = torch.cat((commitments(original),target))
    errors = []
    for i in range(12):
        error = goal-torch.cat((commitments(net),pool(net)))
        peak = error.abs().max().item()
        errors.append(peak.hex())
        if peak < 3e-12:
            break
        if i:
            J = torch.cat((fold(gradients(front)),gradients(extra).mean(dim=0)[want]))
            require(rank(J)==len(J), "unstable rank")
        delta = torch.zeros(len(mask),dtype=torch.double)
        delta[mask] = torch.linalg.lstsq(J,error,driver="gels").solution
        with torch.no_grad():
            for p,d in zip(net.parameters(),delta.split([p.numel() for p in net.parameters()]),strict=True):
                p.add_(d.view_as(p))
    else:
        raise ValueError("write failed")
    require(extract(net,len(extra))==(programs,code), "retention")
    require(locked(net)==locked(original) and undo(net,journal).export()==original.export(), "undo")
    result = dict(protected=len(keep), written=len(want), ranks=ranks, errors=errors,
                  changed=int((writable()!=start).sum()), retained=len(programs),
                  drift=(commitments(net)-commitments(original)).abs().max().item().hex())
    print("install",payload,result,flush=True)
    return dict(stage=38, ancestor=MODEL, weights=net.export(), state=ident(net.export()),
                journal=journal, pool=len(extra), evidence=result)


def load_child(pin):
    data = reopen("reader38.holo",pin)
    original, programs = parent()
    net = recover(data["weights"])
    require(data["ancestor"]==MODEL and data["state"]==ident(net.export()),"lineage")
    require(locked(net)==locked(original) and undo(net,data["journal"]).export()==original.export(),
            "weight protections")
    old, code = extract(net,data["pool"])
    require(old==programs, "old instructions")
    return old[-1], code
