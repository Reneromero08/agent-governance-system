"""Freeze both deployment schedules, disabled controls and the elimination reference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import (BUDGET, HERE, PARENT_PIN, WIDTH, bits, check, decode, development, digest, ident,
                    mode, pins, retain, validate)
from closure.ask import PIN, cold
from cold import publish
from compose import active, direct, finish, minimal
from ledger import span
from closure.panels import fresh
from reflect import disguise, restore
from search import explore

ADMITTED = "9a8202fff74bdac967c9ef97681a557b74942082b0a517dd53ca02184dceb953"
FILES = ("admission.json", "successor.holo", "training.json", "Emitted.lean", "ask.py",
         "compare.py", "panels.py", "../../panel.py")
ARMS = ("parent", "direct", "active", "seeds_only", "rule_only", "elimination")


def elimination(rows):
    # Independent pivot construction. No parent, learned rule, or case type.
    pivots, space = {}, [0]
    for j, row in enumerate(rows):
        path = 1 << j
        while row:
            k = row.bit_length()
            if k not in pivots:
                pivots[k] = row, path
                break
            value, used = pivots[k]
            row ^= value
            path ^= used
        if not row:
            space += [x ^ path for x in space]
    family = minimal(space[1:])
    words = [list(bits(m)) for m in family if m.bit_count() <= WIDTH]
    return dict(family=family, words=words, complete=True, status="witness" if words else "absent",
                count=len(space)-1, census=ident(sorted(space[1:])))


def compare(obs, r, pattern, code):
    rows = validate(obs)
    raw = explore(rows, pattern)
    # The full-set rank was already queried at the root by each reader.
    dim = len(rows)-span(rows)
    replay = direct(rows, raw, dim, code)
    alone = active(rows, pattern, None)
    check((r["trace"], r["seed_hash"], r["ranks"]) ==
          (alone["trace"], alone["seed_hash"], alone["ranks"]), "Changed leaf schedule")
    check(replay["ranks"] == raw["ranks"] <= BUDGET and r["ranks"] <= BUDGET, "Budget overrun")
    return dict(parent=publish(raw), direct=replay, active=r, seeds_only=alone,
                rule_only=finish(rows, dim, [], code), elimination=elimination(rows))


def run(write):
    before = pins(*FILES)
    admission = decode((HERE/"admission.json").read_bytes())
    check(before["admission.json"] == ADMITTED and admission["parent"] == PARENT_PIN and
          admission["hashes"] == pins(*admission["hashes"]) and before["successor.holo"] == PIN,
          "Bad lineage")
    log = decode((HERE/"training.json").read_bytes())
    check(log["hashes"] == pins(*log["hashes"]), "Training changed")
    old = development()
    check(ident(old) == admission["inputs"], "Wrong development stream")
    new, cases = fresh(old)
    views = old+new
    changed, orders = disguise(views, 31874591)
    p, code = admission["pattern"], admission["program"]
    warm = [active(validate(s), p, code) for s in views]
    out = cold(views+changed)
    original, alternate = out["answers"][:len(views)], out["answers"][len(views):]
    check((out["pattern"], out["program"]) == (p, code) and warm == original,
          "Cold and warm answers differ")
    for a, b, order in zip(original, alternate, orders, strict=True):
        check((a["complete"], a["status"]) == (b["complete"], b["status"]) and
              set(a["family"]) == restore(b["family"], order) and
              {sum(1 << j for j in w) for w in a["words"]} ==
              {sum(1 << order[j] for j in w) for w in b["words"]}, "Changed under relabeling")
    restart = dict(warm=ident(warm), cold=ident(original), alternate=ident(alternate),
                   transformed=ident(changed), order=ident(orders), checked=len(views))
    print("Cold restart", restart, flush=True)
    records = [compare(s, r, p, code) for s, r in zip(views, original, strict=True)]
    check(ident([r["parent"] for r in records[:len(old)]]) == log["observation"]["published"],
          "Parent changed")
    check(before == pins(*FILES), "Changed implementation")
    locked = dict(hashes=before, restart=restart, cases=cases, development=len(old),
                  views=ident(views), fresh=new, records=records)
    print("Locked results", retain("answers.json", locked, write), flush=True)


if __name__ == "__main__":
    run(mode())
