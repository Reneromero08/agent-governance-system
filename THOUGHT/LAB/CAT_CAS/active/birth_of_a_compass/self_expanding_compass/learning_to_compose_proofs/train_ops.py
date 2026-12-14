"""Train entirely on practice, write a child reader, recover and roll it back.

FRAME: bridge
CONSTRUCTION INPUTS: practice maps, fixed algebra and inherited response bank
VERIFICATION INPUTS: holdouts are absent from this module
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws
"""
import sys
from program import fit, run, grade
from relations import shifts, need
from installation import latest, install, seal, MODEL, restore, source, ident, OLD, digest


def train(mode):
    panels = [shifts(m,3700100+100*m+i) for m in (2,3,4) for i in range(10)]
    code, study = fit(panels)
    scores = {}
    for arm in ("direct","round","plain","order","basis","learned","active","full"):
        traces = [run(p,code,arm) for p in panels]
        data = [grade(p,t) for p,t in zip(panels,traces)]
        scores[arm] = [list(map(sum,zip(*data))),sum(t["cost"] for t in traces)]
    print("training",code,study["grammar"], scores,flush=True)
    parent, reader = latest()
    after, journal, report = install(parent,reader,code)
    files = source("protocol.md","train_ops.py","program.py","relations.py","installation.py")
    inherited = {k:digest((OLD/k).read_bytes()) for k in
                 ("turn_cold.py","blend_writer.py","extend_writer.py","horizon_writer.py",
                  "short_write.py","evidence.py")}
    event = dict(origin=MODEL, study=study, program=code, training=scores,
                 write=report, inputs=files, inherited=inherited)
    packet = dict(stage=37, origin=MODEL, weights=after.export(), state=report["new_state"],
                  journal=journal, trial=ident(event), pool=len(report["ranks"]))
    pin = seal("reader37.holo",mode,packet)
    need(restore(pin)==code,"incorrect cold program")
    seal("discovery.holo",mode,dict(reader=pin,event=event))


if __name__ == "__main__":
    need(sys.argv[1:] in (["record"],["check"]) and not sys.flags.optimize,"record or check")
    train(sys.argv[1])
