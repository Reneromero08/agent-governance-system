"""Enumerate every signed deck, verify old blindness and predict measurements by direct counting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from functools import lru_cache
from random import Random

from base_joint import BOOK, check, digest, ident


@lru_cache(None)
def truth(mask):
    # Construct each truth table via independent one-bit contributions.
    vec = [0]
    for j in range(8):
        vec += [val ^ ((mask >> j) & 1) for val in vec]
    return sum(v << i for i, v in enumerate(vec))


ALL = (1 << 256)-1


def members(mask, sign):
    return truth(mask) ^ (0 if sign else ALL)


def predict(deck, vector):
    return deck.bit_count()-2*(deck & vector).bit_count()


def census(tables):
    codes = BOOK[0]+BOOK[1]
    check(len(set(codes)) == 128 and len(set(tables)) == 3, "Not three distinct questions")
    flat = tuple(predict(ALL, v) for v in tables)
    obs, examples = {}, []
    for mask in codes:
        for sign in range(2):
            deck = members(mask, sign)
            check(deck.bit_count() == 128, "Wrong size")
            for value in range(16):
                block = 65535 << (16*value)
                col = sum(1 << (16*i+value) for i in range(16))
                check((block & deck).bit_count() == (col & deck).bit_count() == 8,
                      "Unpaired information")
            old = [predict(deck, truth(probe)) for probe in BOOK[0]]
            check(all(v == (128*(-1)**sign if mask == q else 0)
                      for q, v in zip(BOOK[0], old)), "Earlier observation changed")
            signature = tuple(predict(deck, v) for v in tables)
            check(signature not in obs and signature != flat, "Noninjective")
            obs[signature] = (mask, sign)
            if mask == BOOK[1][0]:
                examples.append(dict(mask=mask, orientation=sign, old_nonzero=sum(v != 0 for v in old),
                                     instrument=list(signature)))
    return dict(signed=len(obs), old_responses=len(obs)*64, flat=list(flat),
                one_frame_laws=2*len(obs), held_example=examples, spectra=ident(sorted(obs.items())))


def translate(rule, cue):
    r, offset = divmod(rule, 64)
    shifted = sum(1 << ((j+r)%6) for j in range(6) if cue & (1 << j))
    return shifted ^ offset


def all_cues():
    # Distinct code pairs imply unique compatible rules. The previous
    # exhaustive 99 bound already treats selecting either cue adaptively.
    pairs = states = 0
    for cue in range(64):
        for j in range(6):
            other = cue ^ (1 << j)
            seen = {(translate(h, cue), translate(h, other)) for h in range(384)}
            check(len(seen) == 384, "Aliased rotation")
            pairs += 1
            states += len(seen)
    return dict(pairs=pairs, rules_per_pair=384, both_dictionaries=2*states)


def invoice(world, slot, table, log):
    mask = None
    if world["rule"] is None:
        deck = ALL
    else:
        code = translate(world["rule"], world["cues"][slot])
        mask = BOOK[world["family"]][code]
        deck = members(mask, world["sign"][slot])
    n = deck.bit_count()
    rng = Random(world["seed"]*128+32*slot+len(log))
    stamp = digest(bytes(rng.getrandbits(1) for _ in range(n)))
    count = predict(deck, table)
    log.append([slot, table, count, n, stamp, stamp])
    return count


def account(logs, stage):
    n = sum(map(len, logs))
    rows = sum(item[3] for events in logs for item in events)
    check(ident(logs) == stage["receipts"] and stage["requests"] == n and stage["shots"] == rows,
          "Measurement, purchase or restoration mismatch")
    return dict(purchases=n, paired_rows=rows, physical_table_lookups=4*rows)


def inspect_trials(batch, sessions, answers, tables, locked, cold):
    calibration, continuation = [], []
    refused, done = [0, 0], [0, 0]
    check(len(batch) == len(sessions) == len(answers) == 896 and
          {w["seed"] for w in batch} == {77000000+1000*d+j for d in (0, 1) for j in range(448)},
          "Unexpected installation set")
    for w, rec, replies in zip(batch, sessions, answers, strict=True):
        d, h = w["family"], w["rule"]
        check(w["seed"] == 77000000+1000*d+(w["seed"]%1000) and
              (h == w["seed"]%1000 if w["seed"]%1000 < 384 else h is None), "Incorrect rule")
        check(rec["family"] == d and len(set(w["cues"])) == 4 and
              (w["cues"][0]^w["cues"][1]).bit_count() == 1, "Wrong cues")
        start, after = [], []
        calibration.append(start)
        continuation.append(after)
        if h is None:
            for t in tables:
                invoice(w, 0, t, start)
            check(rec["status"] == "flat" and rec["surviving"] == list(range(384)) and
                  not rec["observations"] and rec["rule"] is None and replies is None,
                  "Spurious observation")
            refused[d] += 1
            continue
        remaining = list(range(384))
        for k, cue in enumerate(w["cues"]):
            word = translate(h, cue)
            mask = BOOK[d][word]
            if k < 2:
                values = [invoice(w, k, t, start) for t in tables]
                confirm = invoice(w, k, truth(mask), start)
                remaining = [r for r in remaining if translate(r, cue) == word]
                expected = dict(cue=cue, joint=values, mask=mask, calibration=confirm,
                                survivor_count=len(remaining), commitment=ident(remaining))
                check(rec["observations"][k] == expected and confirm == 128*(-1)**w["sign"][k],
                      "Invalid calibration")
            else:
                confirm = invoice(w, k, truth(mask), after)
                check(replies[k-2] == dict(cue=cue, mask=mask, sign=w["sign"][k]) and
                      confirm == 128*(-1)**w["sign"][k], "Wrong deployment")
        check(rec["rule"] == h and rec["status"] == "ready" and rec["surviving"] == remaining == [h]
              and len(rec["observations"]) == len(replies) == 2, "Incorrect program")
        done[d] += 1
    return dict(complete=done, refused=refused, calibration=account(calibration, locked),
                follow=account(continuation, cold))
