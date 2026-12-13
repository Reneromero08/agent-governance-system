"""Reveal only the preselected refinement to each one-digit branch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B exchange188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from digitbase import ARMS, P, check, digit, finish, micro, options, pins, require


def align(forms, packets):
    by_packet = {tuple(micro(f["first"][p-1]) for p in P): f for f in forms}
    require(len(by_packet) == len(forms) == len(packets), "Nonunique alignment")
    ordered = [by_packet.pop(tuple(v)) for v in packets]
    require(not by_packet, "Missing row")
    return ordered


def reply(form, packet, requests):
    require(set(requests) == set(ARMS[1:]) and requests["two"] == 2, "Requests")
    return {k: digit(form["first"][p-1], packet[P.index(p)]) for k, p in requests.items()}


def exchange(write):
    src = pins("exchange188.py", "catalogue.json", "public.json", "choices.json")
    packets = check("public.json")["packets"]
    forms = align(check("catalogue.json")["forms"], packets)
    choices = check("choices.json")["rows"]
    rows = [reply(f, x, c["request"]) for f, x, c in zip(forms, packets, choices, strict=True)]
    finish("replies.json", src, write, rows=rows)


if __name__ == "__main__":
    exchange(options(__doc__).write)
