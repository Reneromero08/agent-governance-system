"""Ask the restored family the very questions that originally triggered learning.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from common import HOME, OLD, check, ident, keep, mode, pins, read, residual, span, worker
from admit import TRAINED
from cold import PIN
from geometry import import_memory
from ledger import legal
from views import bits


def member(family, mask):
    return span(family+[mask]) == span(family)


def run(write):
    log = read("discovery.json", TRAINED)
    names = ("revisit.py", "discovery.json", "cold.py", "aperture.holo", "../diagnosis/learned.holo")
    episodes = import_memory((OLD/"learned.holo").read_bytes(), log["hashes"][names[-1]])
    ids = sorted({pair[k] for pair in log["conflicts"] for k in ("source", "other")})
    surveys = [{k: episodes[i]["survey"][k] for k in ("lines", "response")} for i in ids]
    new = worker("cold.py", dict(packet=(HOME/"aperture.holo").read_text(), surveys=surveys))
    check(new["view"] == ident(surveys), "Changed history")
    families, queries = {}, 0
    for i, obs, result in zip(ids, surveys, new["answers"], strict=True):
        check(result["complete"], "No answer on a triggering device")
        families[i] = result["family"]
        for m in range(1, 1 << len(obs["response"])):
            predicted = member(families[i], m)
            check(predicted == (residual(obs["response"], bits(m)) == 0), "Wrong family membership")
            queries += 1
    resolved = []
    for pair in log["conflicts"]:
        i, j = pair["source"], pair["other"]
        mask = legal(pair["word"], len(episodes[i]["survey"]["response"]))
        decisions = [member(families[t], mask) for t in (i, j)]
        check(decisions == [v == 0 for v in pair["effects"]] == [True, False],
              "Representation still aliases the original action")
        resolved.append(dict(**pair, predictions=decisions))
    evidence = dict(hashes=pins(*names), groups=len({x["state"] for x in resolved}),
                    resolved=resolved, programs_checked=queries,
                    families={str(k): v for k,v in families.items()})
    print("Revisited", len(resolved), queries, keep("revisit.json", evidence, write), flush=True)


if __name__ == "__main__":
    run(mode())
