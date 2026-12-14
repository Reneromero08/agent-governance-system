"""Compare the public stress test to actual retention and a write restricted to new columns.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve the actual inherited representation when the learning capacity changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible neural write stress test, no policy promotion
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revising_the_learning_schedule"))
import carry_revision as live
from CAT_CAS.active.birth_of_a_compass.neon_compass_aids.aperture_widening import widen_aperture as w
from apparatus import parcel, open_record
from ledger import pack, check, digest, ident
import numpy as np
import torch

PIN = "568f8aa7e95e3cf84bdda9d8134c49782190eae5f28c51b90c907bfe8ba778fe"
SOURCE = "6aee1c5a97d1935b90f3853beda389f966d1657eb80c67ddaa82718e75ef7e7a"


def legacy():
    check(digest(Path(w.__file__).read_bytes())==SOURCE and w.VIEWS_16==live.access.VIEWS,
          'Widening interface changed')
    packet = live.read("revision.holo",PIN,live.WEIGHTS)
    previous,_,layout = live.original()
    check(ident(previous)==packet['rollback'],'Missing rollback')
    k = live.sensor.previous.reference()[2]
    old = live.old
    moved = torch.cat([live.access.prompts(),live.student.coordinates(),live.sensor.previous.basis(),
                       live.sensor.prompts(),old.prior.parent["prompts"](),old.prior.prompts(),
                       old.parent.prompts(),old.prompts()])
    pieces = [(0,live.constraints()[:-24]),(k,moved),*live.base.segments(layout),
              (packet["write"]["view"],live.prompts())]
    check(sum(len(x) for v,x in pieces)==packet["write"]["constraints"]==1325,'Legacy count')
    return packet['weights'],pieces


def legacy_read(model,pieces):
    return torch.cat([w.observe_legacy_view(model,x,v) for v,x in pieces])


def fresh_read(model,pieces):
    return torch.cat([w.observe_wide_view(model,x,s) for s,x in pieces])


def fit(before,pieces,fresh,target,protected):
    model = w.WidenedAperture.widen_from_16(before,d_new=24,seed=20261214)
    names = list(model.named_parameters())
    start = model.export()
    # Only new input columns of the eight real projection matrices.
    masks = []
    for name,p in names:
        allow = torch.zeros_like(p,dtype=torch.bool)
        if ".attn." in name and p.shape==(24,24):
            allow[:,16:] = True
        masks.append(allow.flatten())
    mask = torch.cat(masks)
    check(mask.sum().item()==8*24*8,'Unexpected architecture')

    @torch.no_grad()
    def values():
        values_new = fresh_read(model,fresh)
        return torch.cat([legacy_read(model,pieces),values_new]) if pieces else values_new

    history = []
    for step in range(8):
        residual = target-values()
        history.append(residual.abs().max().item().hex())
        if residual.abs().max().item()<3e-12 or step==7:
            break
        jac = torch.cat([w.vmap_jacobian_legacy(model,x,v) for v,x in pieces]+
                        [w.vmap_jacobian_wide(model,x,s) for s,x in fresh]).detach()
        if protected:
            jac = jac[:,mask]
        gram = jac@jac.T
        reg = torch.eye(len(jac),dtype=gram.dtype)*(gram.diag().mean()*1e-12)
        delta = jac.T@torch.linalg.solve(gram+reg,residual)
        if protected:
            whole = torch.zeros_like(mask,dtype=delta.dtype)
            whole[mask] = delta
            delta = whole
        with torch.no_grad():
            for (_,p),chunk in zip(names,delta.split([p.numel() for _,p in names]),strict=True):
                p.add_(chunk.view_as(p))
    # Reopen only the fitted bytes before measuring anything.
    output = model.export()
    cold = w.WidenedAperture(d=24,heads=6).eval()
    with torch.no_grad():
        for name,p in cold.state_dict().items():
            u = torch.from_numpy(np.frombuffer(bytes.fromhex(output[name]),dtype="<f8").copy())
            p.copy_(u.view_as(p))
    check(cold.export()==output,'Cold restart')
    if protected:
        init = w.WidenedAperture.widen_from_16(before,d_new=24,seed=20261214)
        old = torch.cat([p.flatten() for p in init.parameters()])
        new = torch.cat([p.flatten() for p in cold.parameters()])
        check(torch.equal(old[~mask],new[~mask]),'A locked parameter moved')
    return cold,dict(history=history,start=ident(start),finish=ident(output),
                     writable=int(mask.sum()) if protected else len(mask))


def run(mode):
    check(mode in ('record','check'),'Use check or record')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(43251)
    weights,actual = legacy()
    x = w.random_phasors(1325,16,9108405)
    surrogate = [(v,z) for (v,_),z in zip(actual,x.split([len(q) for _,q in actual]),strict=True)]
    fresh = list(enumerate(w.random_phasors(600,24,20261299).split(200)))
    digits = torch.tensor(np.random.default_rng(20261299).integers(0,4,600),dtype=torch.double)
    before = w.WidenedAperture.widen_from_16(weights,d_new=24,seed=20261214)
    baseline = live.Aperture.reopen(weights)
    with torch.no_grad():
        expected = torch.cat([live.access.observe(baseline,q,v) for v,q in actual])
        old_error = (legacy_read(before,actual)-expected).abs().max().item()
        check(old_error<3e-12,'Initial widening')
        extra = fresh_read(before,fresh)
        target = extra+digits*.01/3
    print('Actual prompts',[(v,len(q)) for v,q in actual],old_error,flush=True)
    reports = {}
    for key,pieces in [('random',surrogate),('archive',actual),('columns',[])]:
        with torch.no_grad():
            required = torch.cat([legacy_read(before,pieces),target]) if pieces else target
        after,report = fit(weights,pieces,fresh,required,key=='columns')
        with torch.no_grad():
            drift = legacy_read(after,actual)-expected
            err = drift.abs()
            new = fresh_read(after,fresh)
            uncoded = (new-extra)*3/.01
            report.update(above_tolerance=int((err>=3e-12).sum()),worst=err.max().item().hex(),
                          last_five_digit_change=(drift[-5:]*3/live.UNIT).round().int().tolist(),
                          new_error=(new-target).abs().max().item().hex(),
                          digits=int((uncoded.round()==digits).sum()),
                          fit_ok=float.fromhex(report['history'][-1])<3e-12)
            print(key,report,flush=True)
            reports[key] = report
    restored = w.WidenedAperture.widen_from_16(weights,d_new=24,seed=20261214)
    check(ident(restored.export())==ident(before.export()) and
          digest((live.ROOT/"revision.holo").read_bytes())==PIN,'Rollback')
    data = dict(reports=reports,pin=PIN,source=SOURCE,initial_max=old_error.hex(),
                program=live.decode(weights,actual[-1][0]),weights=ident(weights),
                legacy=[[v,len(x),digest(x.detach().numpy().tobytes())] for v,x in actual],
                reader=digest(Path(__file__).read_bytes()),rollback=ident(restored.export()))
    kind = "compass.preserved_aperture.v1"
    raw = parcel(kind,data,"compare_retention_after_writes")
    path = HERE/"retention.holo"
    if mode=='record' and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    check(path.read_bytes()==raw and open_record(raw,digest(raw),kind)==data,'Evidence mismatch')
    print('Verified',digest(raw),len(raw))


if __name__=="__main__":
    run(*sys.argv[1:])
