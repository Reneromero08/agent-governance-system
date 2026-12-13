"""Audit all twelve one-coordinate alternatives after freezing the wave forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B enumerate188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from digitbase import ARMS, P, check, digit, finish, midpoint, options, pins, require, seven
from choose188 import blind_map, fit
from exchange188 import align
from forecast188 import LINKS, refine


def record_fit(x):
    result = fit(x)
    return dict(r=result["wide"]["r"], raw=result["wide"]["raw"], flag=result["narrow"]["flag"],
                changed=result["receipt"]["changed"])


def run(args):
    src = pins("enumerate188.py", "exchange188.py", *LINKS, "catalogue.json", "predictions.json")
    packets = check("public.json")["packets"]
    ordered = align(check("catalogue.json")["forms"], packets)
    answers = check("replies.json")["rows"]
    choices = check("choices.json")["rows"]
    initial = check("predictions.json")
    rows, jobs = [], []
    for x, f in zip(packets, ordered, strict=True):
        digits = [digit(f["first"][p-1], v) for p, v in zip(P, x, strict=True)]
        for p, z in zip(P, digits, strict=True):
            jobs.append(refine(x, p, z))
        jobs.append([midpoint(v, z) for v, z in zip(x, digits, strict=True)])
        translated = seven(f["first"][1], x[0])
        require(-5 <= translated <= 5, "Rounded control")
        jobs.append([(10*x[0]+translated)/10**7]+[v/10**6 for v in x[1:]])
        rows.append(dict(digits=digits, rounded=translated))
    results = blind_map(record_fit, jobs, args)
    m = len(P)+2
    require(len(results) == m*len(rows), "Incomplete alternatives")
    for i, (entry, selected, reply, ids) in enumerate(
            zip(rows, choices, answers, initial["ids"], strict=True)):
        block = results[m*i:m*(i+1)]
        entry.update(singles=block[:-2], all=block[-2], round2=block[-1])
        for arm in ARMS[1:]:
            j = P.index(selected["request"][arm])
            wide = initial["outcomes"][ids[arm]]["fit"]["wide"]
            require(reply[arm] == entry["digits"][j] and
                    all(wide[k] == block[j][k] for k in ("r", "raw")), "Alternative changed")
    finish("alternatives.json", src, args.write, rows=rows)


if __name__ == "__main__":
    run(options(__doc__))
