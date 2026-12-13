"""Score only the locked blind programs after their separate two-cue restart.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from collections import defaultdict
import numpy as np

from bridge import HOME, INITIAL, check, decode, hashes, ident, mode, preserve
from cycle import ARMS, basket, record
from census_joint import accounting, cover, follow, invoice, trace
from receipt import FOUND, open_record, restore, wrap
from blind_joint import brief, competition
from hunter import ask
from lineage import OLD
from origin import development
from native import Aperture
from compose import active


def regression(last):
    # Use the final edited core here, never the archived pilot weights.
    prior = decode((OLD/"answers.json").read_bytes())
    recovered = Aperture.reopen(last["weights"]).emit()
    results = [active(view["response"], last["pattern"], recovered)
               for view in development()+prior["fresh"]]
    check(len(results) == 216 and ident(results) == prior["restart"]["warm"]
          and recovered == last["code"], "Earlier mode lost")
    return dict(unchanged=len(results), replay=ident(results), code=recovered)

BUDGETS = [4, 8, 12, 16, 20]


def paired(first, second, seed):
    change = np.array(first, dtype=int)-np.array(second, dtype=int)
    check(len(change) == 128, "Unpaired installations")
    sampled = np.random.default_rng(seed).choice(change, size=(10000, len(change)))
    interval = np.quantile(sampled.mean(axis=1), [.025, .975]).tolist()
    gain = float(change.mean())
    return dict(delta=gain, interval=interval, wins=int(sum(change > 0)), losses=int(sum(change < 0)),
                clears=gain >= .10 and interval[0] > 0)


def check_training(rd, acquired, state):
    env = basket("train", rd)
    ledger = defaultdict(list)
    costs, successes = {}, {}
    for arm, trials in acquired["work"].items():
        learning = arm == "acquire"
        worlds = env["explore" if learning else "validate"]
        found = [trace(w, i, r, 128 if learning else 20, ledger[arm])
                 for i, (w, r) in enumerate(zip(worlds, trials, strict=True))]
        if learning:
            check(found == state["evidence"][-1], "Unsupported training evidence")
        successes[arm] = [sum(k is not None for k in found), -len(ledger[arm])]
        costs[arm] = sum(v["work"] for v in trials)
    change = state["updates"][-1]
    check(change["before"] == successes["prior"] and
          all(successes[k] == v for k, v in change["validation"].items()), "Bad validation score")
    if change["chosen"] is not None:
        check(successes["prior"] < successes[change["chosen"]] == max(
            change["validation"].values()), "Unjustified change")
    usage = accounting(acquired["charges"], ledger)
    return dict(arm_cost=costs, scores=successes, usage=usage, bytes=acquired["bytes"],
                key=change["chosen"], parameters=sum(change["fit"]["changed"].values())
                if change["fit"] else 0)


def verify_actions(world, i, item, code, weights, randomized):
    def buy(slot, query):
        return invoice(world, i, slot, query)[3]
    r = ask(world["cues"][:2], code, weights, buy, shuffle=9100+i if randomized else None)
    check(brief(r) == item, "Changed route")


def evaluate(rd, reader, later, state, ranks, archive):
    env = basket("discover", rd)
    raw = (HOME/f"found{rd}.holo").read_bytes()
    result = open_record(raw, reader["pin"], FOUND)
    check(reader["parent"] == result["parent"] == later["parent"] and
          reader["loaded"] == later["loaded"] == ident([state["code"], ranks]) and
          raw == wrap(FOUND, result) and set(result["answers"]) == set(later["replies"]) ==
          set(ARMS), "Unmatched reader or control")
    ledger, cold = defaultdict(list), defaultdict(list)
    outcomes, records = {}, {}
    arms = competition(state, ranks)
    for arm in ARMS:
        tested = result["answers"][arm]
        check(len(tested["fresh"]) == len(later["replies"][arm]) == 128 and
              len(tested["null"]) == 16, "Missing test episode")
        successes, curves, work, refused = [], [], 0, 0
        for group in ("fresh", "null"):
            for i, world in enumerate(env[group]):
                item = tested[group][i]
                verify_actions(world, i, item, state["code"], arms[arm], arm == "random")
                if arm == "edited":
                    verify_actions(world, i, item, state["code"], archive[rd], False)
                rule = trace(world, i, item, 20, ledger[arm+"."+group])
                if group == "null":
                    refused += rule is None
                else:
                    valid = follow(world, i, rule, later["replies"][arm][i], cold[arm+".follow"])
                    successes.append(valid)
                    curves.append(len(item["path"]) if valid else 21)
                    work += item["work"]
        records[arm] = dict(valid=sum(successes), null_refusals=refused, prediction_terms=work,
                            curve=[sum(c <= b for c in curves) for b in BUDGETS],
                            follow=len(cold[arm+".follow"]), trials=len(ledger[arm+".fresh"]),
                            pattern=ident(successes))
        outcomes[arm] = successes
    usage = accounting(reader["charges"], ledger)
    replay = accounting(later["charges"], cold)
    gains = {k: paired(outcomes["edited"], outcomes[k], 16452+rd) for k in ARMS if k != "edited"}
    passed = all(gains[k]["clears"] for k in ("original", "prior")) and (
        records["edited"]["null_refusals"] == 16 and
        records["edited"]["valid"]*2 == records["edited"]["follow"])
    return dict(arms=records, comparisons=gains, verified=passed, usage=usage, replay=replay,
                cold_bytes=len(raw), same_direct=result["answers"]["edited"] == result["answers"]["direct"])


def run(write):
    trained, predicted, resumed = [record(s) for s in ("train", "discover", "follow")]
    inputs = ["train.json", "discover.json", "follow.json", "judge_joint.py", "census_joint.py",
              "../learned_coordinates/closure/answers.json"]
    pin, previous, chain = INITIAL, None, []
    for rd in range(1, 4):
        h = trained[str(rd)]
        raw = (HOME/f"generation{rd}.holo").read_bytes()
        state, ranks = restore(raw, h["pin"])
        check(state["previous"] == h["parent"] == pin and h["pin"] ==
              predicted[str(rd)]["parent"] and len(state["layers"]) == rd and
              h["loaded"] == ident([state["code"], ranks[:-1]]), "Disconnected parent")
        if previous:
            check(all(state[k][:-1] == previous[k] for k in ("layers", "evidence", "updates"))
                  and state["updates"][-1]["start"] == ident(previous["weights"]),
                  "Changed ancestor or reset parameters")
        else:
            base = decode(state["base"])["geometry"]["coordinates"]["proposal"]
            check(state["updates"][0]["start"] == ident(base["weights"]), "Pilot reset")
        chain.append((state, ranks, check_training(rd, h, state)))
        previous, pin = state, h["pin"]
    last, archive, _ = chain[-1]
    old_mode = regression(last)
    results = []
    for i, (state, ranks, training) in enumerate(chain, 1):
        check(ranks == archive[:i+1], "Lost discovery policy")
        evaluation = evaluate(i, predicted[str(i)], resumed[str(i)], state, ranks, archive)
        results.append(dict(training=training, **evaluation))
        print("Round", i, training["key"], {a: row["valid"] for a, row in evaluation["arms"].items()},
              "gain vs previous", evaluation["comparisons"]["prior"], flush=True)
    all_results = dict(hashes=hashes(*inputs), finite=cover(), prior=old_mode, budgets=BUDGETS,
                       repeated_earlier_actions=3*(128+16), rounds=results,
                       passed=all(t["verified"] for t in results))
    print("Three rehearsals", all_results["passed"], preserve("scores.json", all_results, write))


if __name__ == "__main__":
    run(mode())
