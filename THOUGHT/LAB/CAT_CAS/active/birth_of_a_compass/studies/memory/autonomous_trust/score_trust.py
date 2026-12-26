"""Price the registered forecasts on all held-out laws after checking both replays.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from fractions import Fraction as F

import numpy as np

from trust_source import HOME, check, digest, journal, read, rows, seal, source_hashes
from audit_clock import physical_words
from audit_trust import ORDER, UNITS, incoming
from freeze_teams import shape
from observable import COST, DEN, estimate, predictive, signal
from replay_trust import fingerprints
from score_validation import G

ON, HALF = ORDER.index("online"), ORDER.index("half")
EVENT = np.arange(3072)
PAIR = EVENT//192
T = EVENT % 96
SWAP = (PAIR+T//32) % 2 == 1
ALL = np.ones(3072, dtype=bool)


def target():
    w, ids = physical_words()
    labels = {tuple(x): int(c) for x, c in zip(w, ids, strict=True)}
    theta = np.array([[shape(4000+i, j) for j in range(32)] for i in range(3072)])
    classes = np.array([[labels[tuple(x)] for x in lineup] for lineup in theta])
    check(np.all(classes == classes[:, :1]), "Reader saw a different shape")
    sent = rows("decisions.jsonl")[0]["broadcasts"]
    delivered = np.asarray(incoming(sent))
    check(np.array_equal(delivered, np.array(sent)[np.where(SWAP,
          EVENT+96*(1-2*(EVENT//96 % 2)), EVENT)]), "Wrong paired switch")
    return UNITS*theta, classes[:, 0] == sent, classes[:, 0] == delivered


def price(actions, y):
    v = actions.transpose(1, 0, 2, 3)
    check(abs(v).max() <= UNITS and abs(y).max() == UNITS, "Range")
    check(4*int(abs(G).sum())*UNITS**2*32 < 2**63, "Team overflow")
    best = ((y@G)*y).sum(-1)
    gain = (((2*y[:, :, None, :]-v)@G)*v).sum(-1)
    err = y[:, :, None, :]-v
    check(np.array_equal(gain, best[:, :, None]-((err@G)*err).sum(-1)), "Gain identity")
    check(np.all(best == best[:, :1]) and best.min() > 0, "Changing optimum")
    return (gain.sum(1), best.sum(1), (gain < 0).sum(1), (gain == 0).sum(1),
            (~v.any(-1)).sum(1))


def isum(a):
    # Full-fleet aggregates can exceed int64 even though single events cannot.
    return sum(map(int, a))


def paired(x, mask):
    # Each pair is one independent unit. Conditional cells can have unequal
    # numbers of events. Keep pooled estimates separate from pair averages.
    means = [np.mean(x[mask & (PAIR == k)], dtype=np.float64) for k in range(16)]
    return estimate(means)


def differential(gain, harm, best, mask, col):
    delta = gain[:, ON]-gain[:, col]
    bad = harm[:, ON]-harm[:, col]
    shift = [isum(delta[mask & (PAIR == k)]) for k in range(16)]
    n = int(mask.sum())
    return dict(gain=paired(delta/COST, mask),
                harm=paired(bad/32, mask), total_numerator=sum(shift),
                recovered_pp=round(100*sum(shift)/isum(best[mask]), 7),
                pairs_won=sum(a > 0 for a in shift), pairs_lost=sum(a < 0 for a in shift),
                events_won=int((delta[mask] > 0).sum()), events_lost=int((delta[mask] < 0).sum()),
                event_mean=str(F(sum(shift), n*COST)), harm_count=isum(bad[mask]))


def summarize(mask, scores, log, sent_ok, delivered_ok, projected, states):
    gain, best, harm, tie, zero = scores
    n = int(mask.sum())
    ideal = isum(best[mask])
    arms, diffs = {}, {}
    for j, label in enumerate(ORDER):
        total = isum(gain[mask, j])
        arms[label] = dict(numerator=total, gain=str(F(total, n*COST)),
                           recovered=round(total/ideal, 10), harmful=isum(harm[mask, j]),
                           unchanged=isum(zero[mask, j]), ties=isum(tie[mask, j]),
                           pair_gain=paired(gain[:, j]/COST, mask),
                           pair_harm=paired(harm[:, j]/32, mask))
        if j != ON:
            diffs[label] = differential(gain, harm, best, mask, j)
    return dict(events=n, decisions=n*32, best=ideal, arms=arms, online_minus=diffs,
                received_correct=isum(delivered_ok[mask]), sent_correct=isum(sent_ok[mask]),
                projected=paired(projected, mask),
                projected_pooled=float(f"{projected[mask].mean():.12g}"),
                log_bits={k: paired(v.mean(1), mask) for k, v in log.items()},
                log_vs_half=paired((log["online"]-log["half"]).mean(1), mask),
                priors={k: paired(states[..., j].mean(1), mask)
                        for j, k in enumerate(("online", "static", "pair"))})


def curves(gain, states):
    curve = []
    for status, active in (("connected", ~SWAP), ("swapped", SWAP)):
        for elapsed in range(32):
            mask = active & (T >= 32) & (T % 32 == elapsed)
            check(int(mask.sum()) == 32, "Missing switch")
            curve.append(dict(line=status, elapsed=elapsed,
                              online=paired(states[..., 0].mean(1), mask),
                              static=paired(states[..., 1].mean(1), mask),
                              pair=paired(states[..., 2].mean(1), mask),
                              online_minus_half=paired((gain[:, ON]-gain[:, HALF])/COST, mask)))
    return curve


def run(batch, lock, write=False):
    check(digest("observable.json") == lock and
          read("observable.json")["digests"] == fingerprints(batch), "Unverified batch")
    obs = read("observable.json")["hashes"]
    check(obs == source_hashes(HOME, obs), "Replay inputs")
    y, sent_ok, delivered_ok = target()
    scores = price(batch[0], y)
    gain, best, harm, _, _ = scores
    states = batch[1][1:].transpose(1, 0, 2)
    log = predictive(states)
    diff, _ = signal(batch)
    by_pair = []
    for i in range(16):
        mask = PAIR == i
        by_pair.append(dict(pair=i, starts_swapped=bool(i%2), correct=isum(delivered_ok[mask]),
                            ideal=isum(best[mask]), projected=round(diff[mask].mean().item(), 16),
                            gains={a: isum(gain[mask, j]) for j, a in enumerate(ORDER)},
                            harm={a: isum(harm[mask, j]) for j, a in enumerate(ORDER)}))
    seal("pairs.jsonl", b"".join(journal(row) for row in by_pair), write)
    groups = {k: summarize(sel, scores, log, sent_ok, delivered_ok, diff, states)
              for k, sel in (("all", ALL), ("connected", ~SWAP), ("swapped", SWAP))}
    check(groups["all"]["log_bits"] == read("observable.json")["relative_log_bits"] and
          groups["all"]["projected"] == read("observable.json")["projected"], "Observable audit")
    result = dict(hashes=source_hashes(HOME, ["score_trust.py", "observable.json", "pairs.jsonl"]),
                  scale=DEN, columns=ORDER, groups=groups, switches=curves(gain, states))
    seal("scores.json", result, write)
    print("Prices", digest("scores.json"), flush=True)
    return result
