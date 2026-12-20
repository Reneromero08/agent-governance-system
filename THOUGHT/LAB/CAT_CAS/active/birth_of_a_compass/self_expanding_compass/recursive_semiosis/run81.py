"""Persist calibration, reopen, then operate unseen reset machines.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, training interventions, current lamps, target, guard and price
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run81.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, value causal tests by guarded control
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from grade80 import scene, check
import reader81 as r

HERE = Path(__file__).resolve().parent
PLAN = HERE.parents[4]/"_research/gates/compass-semiosis/004.plan.json"
BANKS = dict(arbitrary81=791500, interaction81=792500, dense81=793700)
ARMS = r.VIEWS + ("direct", "test", "skip", "disabled", "masked")
PRICES = (1, 3, 7)


def machine(seed):
    world, order = scene(seed)
    x = order[0]
    visible = [x] + [z for z in order if (x ^ z).bit_count() > 1][:16]
    return [(z, world[z]) for z in visible], world


def samples():
    for base in (791000, 792000):
        for seed in range(base+200, base+328):
            rows, world = machine(seed)
            yield rows, [world[rows[0][0] ^ (1 << b)] for b in range(8)]


def deploy(mode, tables):
    from run78 import local, parent, Register
    prior, tag = local(parent.fetch)("refutations80")
    check(tag == "bf1dbfc24f617f2fe95c99ed759245db0b3ce46bb54637bb7f3e384251a4a1f6")
    bank = Register()
    bank.store.update(prior["register"]["stream"])
    slots = sorted(bank.store)
    old = bank.get(slots)
    digits = json.dumps(tables, sort_keys=True, separators=(",", ":")).encode().hex()
    names = bank.put(list(range(16)))
    local(parent.seal)("control81", dict(parent=tag, register=bank.finish(),
                       pages=[names[int(d, 16)] for d in digits]), mode)
    packet, _ = local(parent.fetch)("control81")
    restored = Register()
    restored.store = packet["register"]["stream"]
    check(restored.get(slots) == old)
    ids = sorted(set(packet["pages"]))
    values = dict(zip(ids, restored.get(ids), strict=True))
    blob = "".join(format(values[i], "x") for i in packet["pages"])
    decoded = json.loads(bytes.fromhex(blob))
    check(decoded == tables)
    restored.check_parent()
    print("restored", len(blob)//2, dict(restored.cost), flush=True)
    return decoded


def operate(rows, tables):
    f = r.features(rows)
    for t, g in r.PAIRS:
        ranks = {v: r.rank(tables, f, t, g, v) for v in r.VIEWS}
        for cost in PRICES:
            for arm in ARMS:
                b, p = ranks.get(arm, ranks["full"])
                yield t, g, cost, arm, b, r.choose(p, cost, arm)


def panel(start, tables):
    stats = {arm: Counter() for arm in ARMS}
    prices = {str(c): Counter() for c in PRICES}
    log = []
    for seed in range(start, start+64):
        rows, world = machine(seed)
        x, initial = rows[0]
        decisions = list(operate(rows, tables))
        for t, g, c, arm, b, action in decisions:
            dest = x ^ (1 << b)
            probe = action == "test"
            execute = action == "direct" or (probe and r.success(initial, world[dest], t, g))
            final = world[dest if execute else x]
            ok = r.success(initial, final, t, g)
            bad = execute and not ok
            outcome = dict(net=10*(int(ok)-bad)-c*probe, tests=int(probe),
                           paid=c*probe, repairs=int(ok), losses=int(bad),
                           guard=int(final[g]!=initial[g]), skipped=int(action=="skip"),
                           blocked=int(probe and not execute), verified=int(ok and probe))
            stats[arm].update(outcome)
            if arm == "full":
                prices[str(c)].update(outcome)
                log.append([seed, t, g, c, b, action, int(execute), outcome["net"]])
    return dict(arms=stats, prices=prices), log


def gate(result):
    def record(s):
        return dict(value=s["net"], costs={"training flips": 2048, "visible rows": 17,
                    "tests": s["tests"], "execution": s["repairs"]+s["losses"],
                    "price paid": s["paid"]})
    rows = {}
    for key in ("arbitrary81", "interaction81"):
        a = result[key]["arms"]
        best = max((a[k] for k in ARMS if k!="full"), key=lambda s:s["net"])
        rows[key] = dict(candidate=record(a["full"]), baseline=record(best),
                         valid=True, uncertainty=0, noise=result[key]["prices"]["7"]["tests"],
                         signal=max(0, a["full"]["net"]-a["disabled"]["net"]))
    return dict(plan_sha256=sha256(PLAN.read_bytes()).hexdigest(), trials=["frozen81"], rows=rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    check(mode in ("record", "check"))
    tables = deploy(mode, r.fit(samples()))
    from run79 import save
    save(mode, "fit81.json", tables)
    results, logs = {}, {}
    for name, start in BANKS.items():
        results[name], logs[name] = panel(start, tables)
        print(name, {k:s["net"] for k,s in results[name]["arms"].items()})
    save(mode, "counts81.json", results)
    save(mode, "traces81.json", logs)
    save(mode, "pairs81.json", gate(results))
