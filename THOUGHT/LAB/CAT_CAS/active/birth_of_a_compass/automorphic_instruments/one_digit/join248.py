"""Check raw observations and assemble a deterministic contradiction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_flash248
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
__all__ = ["merge"]


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sequence(value):
    return isinstance(value, (list, tuple))


def _find_witness(clear, warn):
    if not clear or not warn:
        return None

    pair_cost = len(clear) * len(warn)
    sub_cost = 0
    for b in warn:
        pc = b.bit_count()
        if pc >= pair_cost.bit_length():
            sub_cost = pair_cost + 1
            break
        sub_cost += (1 << pc) - 1
        if sub_cost > pair_cost:
            break

    if sub_cost <= pair_cost:
        best = None
        get_clear = clear.get
        for b, sender_b in warn.items():
            a = (b - 1) & b
            while a:
                sender_a = get_clear(a)
                if sender_a is not None:
                    candidate = (a, b, sender_a, sender_b)
                    if best is None or candidate < best:
                        best = candidate
                a = (a - 1) & b
        return best

    ordered_warn = sorted(warn.items())
    for a in sorted(clear):
        sender_a = clear[a]
        for b, sender_b in ordered_warn:
            if a != b and (a & b) == a:
                return (a, b, sender_a, sender_b)
    return None


def merge(width, packets):
    if not _is_int(width) or width <= 0:
        raise ValueError("width must be a positive integer")
    if not _is_sequence(packets) or not packets:
        raise ValueError("packets must be a nonempty list or tuple")

    expected_binding = None
    expected_row = None
    have_provenance = False
    seen_observers = set()
    global_clear = {}
    global_warn = {}
    local_ids = []
    paid = 0
    presses = 0

    for packet in packets:
        if not _is_sequence(packet) or len(packet) != 4:
            raise ValueError("packet must be a 4-element sequence")
        binding, row, observer, observations = packet

        if not isinstance(binding, str) or not binding:
            raise ValueError("binding must be a nonempty string")
        if not _is_int(row) or row < 0:
            raise ValueError("row must be a nonnegative integer")
        if not _is_int(observer) or observer < 0:
            raise ValueError("observer must be a nonnegative integer")
        if not _is_sequence(observations) or not observations:
            raise ValueError("observations must be a nonempty list or tuple")

        if observer in seen_observers:
            raise ValueError("repeated observer packet")
        if not have_provenance:
            expected_binding = binding
            expected_row = row
            have_provenance = True
        elif binding != expected_binding or row != expected_row:
            raise ValueError("mismatched binding or row")

        seen_observers.add(observer)
        local_clear = {}
        local_warn = {}

        for item in observations:
            if not _is_sequence(item) or len(item) != 2:
                raise ValueError("observation must be a (mask, reply) pair")
            mask, reply = item

            if not _is_int(mask) or mask <= 0 or mask.bit_length() > width:
                raise ValueError("mask must be positive and fit width")
            if not _is_int(reply) or reply not in (0, 1):
                raise ValueError("reply must be 0 or 1")

            paid += 1
            presses += mask.bit_count()

            if reply:
                if mask in local_warn:
                    raise ValueError("inconsistent duplicate observation")
                if mask not in local_clear:
                    local_clear[mask] = observer

                if mask in global_warn:
                    raise ValueError("inconsistent duplicate observation")
                previous = global_clear.get(mask)
                if previous is None or observer < previous:
                    global_clear[mask] = observer
            else:
                if mask in local_clear:
                    raise ValueError("inconsistent duplicate observation")
                if mask not in local_warn:
                    local_warn[mask] = observer

                if mask in global_clear:
                    raise ValueError("inconsistent duplicate observation")
                previous = global_warn.get(mask)
                if previous is None or observer < previous:
                    global_warn[mask] = observer

        if _find_witness(local_clear, local_warn) is not None:
            local_ids.append(observer)

    return {
        "paid": paid,
        "distinct": len(global_clear) + len(global_warn),
        "presses": presses,
        "local": tuple(sorted(local_ids)),
        "witness": _find_witness(global_clear, global_warn),
    }
