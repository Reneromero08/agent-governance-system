"""Construct candidate question groups without access to any responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh select248.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from math import comb


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def design(width, active, family):
    if not _is_int(width) or not 6 <= width <= 14:
        raise ValueError("width must leave between 3 and 11 spares")
    if family not in ("single", "xor", "ordered", "union"):
        raise ValueError("invalid family")

    try:
        active_list = list(active)
    except TypeError as exc:
        raise ValueError("invalid active indices") from exc
    if len(active_list) != 3:
        raise ValueError("exactly three active indices required")
    for index in active_list:
        if not _is_int(index) or not 0 <= index < width:
            raise ValueError("active index out of range")
    if len(set(active_list)) != 3:
        raise ValueError("active indices must be distinct")

    active_ids = sorted(active_list)
    active_set = set(active_ids)
    spares = [index for index in range(width) if index not in active_set]
    spare_count = len(spares)

    spare_mask = 0
    for index in spares:
        spare_mask |= 1 << index

    groups = []
    if family == "xor":
        column_count = (spare_count - 1).bit_length()
        codewords = list(range(spare_count))
    elif family in ("ordered", "union"):
        column_count = 1
        while comb(column_count, column_count // 2) < spare_count:
            column_count += 1
        weight = column_count // 2
        codewords = []
        for word in range(1 << column_count):
            if bin(word).count("1") == weight:
                codewords.append(word)
                if len(codewords) == spare_count:
                    break
    else:
        column_count = 0
        codewords = []

    if family != "single":
        seen_groups = set()
        for bit in range(column_count):
            group = 0
            for position, spare in enumerate(spares):
                if codewords[position] & (1 << bit):
                    group |= 1 << spare
            if group == 0 or group == spare_mask or group in seen_groups:
                raise ValueError("invalid code column")
            seen_groups.add(group)
            groups.append(group)

    bare = tuple(1 << index for index in active_ids)
    saturated = tuple((1 << index) | spare_mask for index in active_ids)
    teams = [bare, saturated]

    for group in groups:
        teams.append(tuple((1 << index) | group for index in active_ids))

    if family in ("single", "union"):
        first, second, third = active_ids
        teams.append(tuple(
            (1 << left) | (1 << right) | spare_mask
            for left, right in ((first, second), (first, third), (second, third))
        ))

    all_masks = [mask for team in teams for mask in team]
    if len(all_masks) != len(set(all_masks)) or 0 in all_masks:
        raise ValueError("masks must be globally distinct and nonzero")

    return tuple(teams)
