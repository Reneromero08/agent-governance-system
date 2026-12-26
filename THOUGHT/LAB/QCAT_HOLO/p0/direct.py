"""Byte-oriented direct simulation and a streaming parity control for P0.5."""

if __package__:
    from . import geometry as g
else:
    import geometry as g


def byte_rows(p, left, right, horizon, question):
    if (type(p) is not g.Program or type(left) is not bytes or type(right) is not bytes
            or len(left) != len(right) or not left or max(left) > 1 or max(right) > 1
            or type(horizon) is not int or not 0 <= horizon <= g.MAX_TIME
            or type(question) is not int or not 1 <= question <= 3):
        raise ValueError("invalid problem")
    a, b = bytearray(left), bytearray(right)
    width, period = len(a), max(2, len(a) // 2)
    code, x, y, dx, dy, q = p.code, 0, width - 1, 1, -1, 0
    for t in range(horizon):
        i = 8 * q + 2 * a[x] + 4 * b[y]
        q, flags = code[i], code[i + 1]
        if t + 1 == horizon:
            if question & 2 and x == 0:
                a[0] = flags & 1
            break
        a[x], b[y] = flags & 1, flags >> 1 & 1
        k = t % period
        if flags & 16 and k == 0:
            dx = -dx
        if flags & 32 and k == 1:
            dy = -dy
        if flags & 4:
            if not 0 <= x + dx < width:
                dx = -dx
            if width != 1:
                x += dx
        if flags & 8:
            if not 0 <= y + dy < width:
                dy = -dy
            if width != 1:
                y += dy
    if question == 1:
        return (q & 1,)
    if question == 2:
        return (a[0],)
    return q & 1, a[0]


def parity_sweep(left):
    # Only for the identified identity-write sweep with one left visit per cell.
    return sum(left) & 1, left[0]
