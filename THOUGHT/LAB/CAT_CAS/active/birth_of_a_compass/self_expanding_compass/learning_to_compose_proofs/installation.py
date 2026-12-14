"""Extend the actual Reader 36 response bank, with a reversible journal.

FRAME: bridge
CONSTRUCTION INPUTS: training program, weights and observed protected addresses
VERIFICATION INPUTS: independent reload, retention, inversion and checksum
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "learning_what_to_remember"
sys.path.insert(0,str(OLD))
from turn_cold import MODEL, TRAIN, latest, readrows
from blend_writer import decode_all
from extend_writer import locked, projection, retained, digits, widen, torch, w, live, rights, rank
from horizon_writer import banks, recover, undo, response
from short_write import address, decode as read
from evidence import take, pack, ident, digest, check, envelope, transition, open_record

KIND = "compass.relations."


def seal(name, mode, obj):
    data = json.loads(pack(obj))
    kind = KIND+name
    raw = envelope(kind,data,[transition({},data,"learn which relations to test",0)],
                   "preserve every tied explanation and its verified corrections")
    path = HERE/name
    if mode == "record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw and open_record(raw,digest(raw),kind)==data, "receipt "+name)
    print(name, digest(raw), len(raw), flush=True)
    return digest(raw)


def unseal(name,pin):
    return open_record((HERE/name).read_bytes(),pin,KIND+name)


def source(*names):
    return {s:digest((HERE/s).read_bytes()) for s in names}


def cold(net,count):
    # Rebuild the supplemental prompt bank and read a mean directly.
    base = widen(projection(net))
    extra = banks(37+count)[15:]
    z = ((response(net,extra)-response(base,extra))*3/live.UNIT).reshape(-1,64)
    return decode_all(net,2)+[read(37,z.mean(dim=0).tolist())]


def install(parent,reader,code):
    before = parent.export()
    net = recover(before)
    mask = rights(net)
    def writable(model):
        return torch.cat([p.detach().flatten() for p in model.parameters()])[mask]
    original = writable(net)
    journal = original.numpy().astype("<f8").tobytes().hex()
    old = take("discover36.holo",TRAIN)["event"]["write"]["protected"]
    keep = old + [13*64+i for i in address(36,len(reader[36]))]
    want = address(37,len(code))
    check(len(original)==896 and len(keep)==728 and len(reader)==37,"old interface")
    front = banks(37)

    def forward(model):
        z = response(model,front).reshape(-1,64)
        return torch.cat((z[:13],z[13:].mean(dim=0,keepdim=True))).flatten()[keep]

    def pool(model,group):
        return response(model,group).reshape(-1,64).mean(dim=0)[want]

    def grad(view):
        x,v = view
        return w.vmap_jacobian_wide(net,x,v).detach()[:,mask]

    def protected():
        g = torch.stack([grad(z) for z in front])
        return torch.cat((g[:13],g[13:].mean(dim=0,keepdim=True))).flatten(0,1)[keep]

    first = protected()
    check(rank(first)==len(keep),"protected rank")
    new = []
    ranks = []
    for z in banks(37+len(want))[15:]:
        new.append(grad(z)[want])
        j = torch.cat((first,torch.stack(new).mean(dim=0)))
        ranks.append(rank(j))
        if ranks[-1]==len(j):
            break
    check(ranks[-1]==len(j),"insufficient response rank")
    extra = banks(37+len(new))[15:]
    goal = pool(widen(projection(parent)),extra)
    goal += torch.tensor(digits(37,code),dtype=torch.double)[want]*live.UNIT/3
    target = torch.cat((forward(parent),goal))
    steps = []
    for iteration in range(12):
        err = target-torch.cat((forward(net),pool(net,extra)))
        peak = float(err.abs().max())
        steps.append(peak.hex())
        if peak < 3e-12:
            break
        if iteration:
            j = torch.cat((protected(),torch.stack([grad(z)[want] for z in extra]).mean(dim=0)))
            check(rank(j)==len(j),"rank loss")
        change = torch.zeros(len(mask), dtype=torch.double)
        change[mask] = torch.linalg.lstsq(j,err,driver="gels").solution
        with torch.no_grad():
            for p,d in zip(net.parameters(),change.split([p.numel() for p in net.parameters()])):
                p.add_(d.view_as(p))
    else:
        raise ValueError("installation did not converge")
    check(locked(net)==locked(parent) and undo(net,journal).export()==before, "rollback")
    check(cold(net,len(extra))==reader+[code] and parent.export()==before,"drift")
    report = dict(ranks=ranks, steps=steps, held=len(keep), written=len(want),
                  allowed=len(original), changed=int((writable(net)!=original).sum()),
                  old_state=ident(before), new_state=ident(net.export()),
                  protected=locked(net), retention=retained(projection(parent),net),
                  drift=float((forward(net)-forward(parent)).abs().max()).hex())
    print("inherited:",len(reader),"changed:",report["changed"],"ranks:",ranks,flush=True)
    return net,journal,report


def restore(pin):
    p = unseal("reader37.holo",pin)
    net = recover(p["weights"])
    parent, old = latest()
    check(p["origin"]==MODEL and p["state"]==ident(net.export()),"lineage")
    check(locked(parent)==locked(net) and undo(net,p["journal"]).export()==parent.export(),
          "unrecoverable parent")
    reader = cold(net,p["pool"])
    check(reader[:-1]==old, "changed historical program")
    return reader[-1]
