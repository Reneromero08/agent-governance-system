"""Test the tradeoff between reliable calibration and installed stock.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
import json

from envelopes import exhaust
from prices import compare
from replay_stock import Replay
from sixteen import measure
from stock_model import HERE, PRIOR, Bench, Instruments, Panel, bench, insist, pop


def sources():
    paths = ("PROTOCOL.md", "experiment.py", "stock_model.py", "envelopes.py",
             "replay_stock.py", "prices.py", "sixteen.py",
             "../wiring_invariance/proof.json", "../wiring_invariance/results.json",
             "../wiring_invariance/mobile.py", "../wiring_invariance/traces.py",
             "../wiring_invariance/wire.py", "../blind_deployment/calibrate.py",
             "../blind_deployment/execution.py", "../blind_deployment/groups.py",
             "../blind_deployment/deploy.rs", "../unknown_geometry/panels.py",
             "../task_equivalence/apparatus_tasks.py")
    return {name: sha256((HERE/name).read_bytes()).hexdigest() for name in paths}


def evaluate():
    pinned = sources()
    p = Panel(8)
    rig = Bench(12141600)
    lab = Instruments(p, rig, 12141608)
    replay = Replay(lab)
    prior = json.loads((PRIOR/"results.json").read_bytes())
    insist(lab.hash.hexdigest() != prior["symbols"], "Repeated alphabets")
    prices = compare(p, replay)
    envelope = exhaust(p, replay)
    print("Maximal sets", [r["totals"]["cases"] for r in envelope.values()], flush=True)
    control = measure(replay)
    print("Sixteen", {k: v["wirings"] for k, v in control.items()}, flush=True)
    insist(sources() == pinned, "Inputs changed during verification")
    return dict(sources=pinned, symbols=lab.hash.hexdigest(), prices=prices, envelope=envelope,
                sixteen=control, programs=replay.packets.hexdigest(), tape=pop.receipt(rig.tape),
                registration=rig.archive["tape"])


if __name__ == "__main__":
    opts = bench.options()
    result = evaluate()
    bench.write_or_check(result, str(HERE/"results.json"), opts.write)
    print("Tape", result["tape"])
