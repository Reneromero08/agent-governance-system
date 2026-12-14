"""Count and exhibit violations hidden behind the original one-bit transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh limits247.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from audit246 import validate
from blind246 import discover
from bound235 import pins
from grade246 import saved
from learn246 import FILE, projected
from learn247 import sample, sockets, WIDTH
from peel227 import encoded, mode, need, save

LIMITS = "limits247.json"


def inspect(truth, layout, known):
    size = len(layout)
    places = sockets(layout)[:3]
    validate(truth, size, places, known, True)
    full = (1 << size) - 1
    free = full ^ sum(1 << k for k in places)
    need(free, "Need at least one unused address for this argument")
    baseline = known["baseline"]
    paid = {(i, m) for i, m, _ in known["trace"]}
    total = unseen = boundary = warned = 0
    witnesses = {}
    for i, (lower, upper) in enumerate(known["frontier"]):
        # The sole unobserved candidates for a monotonicity certificate
        # from scratch are boundary masks. A maximal zero cannot be
        # below a minimal one: it includes all free addresses, the latter none.
        need(all((m & free) == 0 for m in lower) and all((m & free) == free for m in upper),
             "Free-bit gap missing")
        need(all((i, m) in paid for m in lower + upper if m), "Boundary not paid")
        boundary += sum(m != 0 for m in lower + upper)
        total += full
        read = sum(k == i for k, _ in paid)
        unseen += full - read
        if not baseline[i]:
            warned += full - read
        # One unseen interior success and one unseen interior failure.
        # Retain all singletons and the all-on reply even on the twin.
        if not baseline[i] and len(witnesses) < 2:
            for mask in range(1, full):
                if (i, mask) in paid or mask.bit_count() < 2:
                    continue
                answer = truth[i][projected(mask, places)]
                key = "hidden_loss" if answer else "hidden_win"
                if key in witnesses:
                    continue
                if answer:
                    a, b = next(t for t in lower if t & mask == t), mask
                else:
                    a, b = mask, next(t for t in upper if t & mask == mask)
                need(a & b == a and a != b, "No strict reversal")

                def twin(row, s):
                    original = truth[row][projected(s, places)]
                    return original ^ ((row, s) == (i, mask))

                replay = discover(size, baseline, twin)
                need(twin(i, a) and not twin(i, b) and all(known[k] == v for k, v in replay.items()),
                     "Paid history distinguishes the twin")
                witnesses[key] = dict(row=i, changed=mask, reversal=[a, b], identical_trace=True)
                if len(witnesses) == 2:
                    break

    need(unseen == total - len(paid) and len(witnesses) == 2, "Incomplete count")
    return dict(width=size, rows=len(truth), possible_nonempty=total, paid=len(paid),
                unchecked=unseen, unchecked_warnings=warned, teaching=boundary,
                monotonicity_from_scratch=total-boundary,
                further_for_95_percent=(95*unseen+99)//100, witnesses=witnesses)


def run():
    original = saved()
    truth, layout, _, _ = sample()
    need(len(layout) == WIDTH, "Input dimensions changed")
    result = inspect(truth, layout, original["sessions"]["full14"])
    print(result)
    return dict(inputs=pins("limits247.py", "audit246.py", "blind246.py", "learn247.py", FILE),
                **result)


if __name__ == "__main__":
    write = mode()
    save(LIMITS, encoded(run()), write)
