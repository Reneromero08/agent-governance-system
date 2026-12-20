"""Check the fixed 14-bit I7 example cited by DEEPSEEK-20261216162304.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: validate the finite I7 claim for unrestricted Boolean readouts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one fixed tuple, no claim about other maps or minimum space
REPRO: python3 -B _refactor/verify_deepseek_i7.py

Each selected (x,r) asserts XOR_j f_j(r XOR A_j x) = AND_5(x).
A contradiction has even multiplicity at every (j,address) and odd target
parity. Only verify() is needed to check the certificate. build() finds one
by Gaussian elimination in successive degrees of the binary group algebra.

Represent an address r by prod_{i in r}(1+U_i), with U_i^2=0. Translation
then acts by multiplication. Each cube (L,K) sums over x subset L and
r subset K. Its projection on table j starts at degree |L|+|K| with
U_K times the product of the linear forms A_j[:,i] for i in L. Higher
terms are recomputed from actual addresses after every elimination step.
All cubes include an input direction and thus cancel on table zero.
"""
import ast
import hashlib
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "CAT_CAS/active/birth_of_a_compass"
          / "neon_compass_aids/knowability_bridge/compass_wall3_all_m_and_i7.py")
SHA256 = "175e8a51e9b7a6ee1e3df3937b584c1990773847c40c2e5507e32c7dcb5efffa"
N = 1 << 14


def verify(selected, matrices):
    """Check raw equation incidence. No degree restriction on any table."""
    if len(selected) != 32 * N or set(selected) != {0, 1}:
        raise ValueError("expected one selection bit per input and address")
    if sum(selected[31 * N:]) % 2 != 1:
        raise ValueError("target parity is even")
    for j, columns in enumerate([[0]*5] + matrices):
        parity = bytearray(N)
        for x in range(32):
            shift = 0
            for i, column in enumerate(columns):
                if x & (1 << i):
                    shift ^= column
            for r, chosen in enumerate(selected[x * N:(x + 1) * N]):
                parity[r ^ shift] ^= chosen
        if any(parity):
            raise ValueError(f"unmatched address in table {j}")


def subsets(word):
    term = word
    while term:
        yield term
        term = (term - 1) & word
    yield 0


def add_cube(selected, inputs, cells):
    for x in subsets(inputs):
        for r in subsets(cells):
            selected[x * N + r] ^= 1


def residual(selected, shifts):
    # Coefficient of U_K in sum_z parity[z] prod_{i in z}(1+U_i).
    blocks = []
    for table in shifts:
        parity = bytearray(N)
        for x, shift in enumerate(table):
            for r, bit in enumerate(selected[x * N:(x + 1) * N]):
                if bit:
                    parity[r ^ shift] ^= 1
        for i in range(14):
            flag = 1 << i
            for z in range(N):
                if z & flag:
                    parity[z ^ flag] ^= parity[z]
        blocks.append(parity)
    return blocks


def exterior(columns):
    # Lowest-degree projection of a cube in the input directions.
    # Over F2 the U_i commute and U_i^2 = 0.
    terms = [[0]]
    for col in columns:
        for group in terms[:]:
            out = set()
            for mask in group:
                remaining = col & ~mask
                while remaining:
                    out ^= {mask | (remaining & -remaining)}
                    remaining &= remaining - 1
            terms.append(sorted(out))
    return terms


def correct(degree, target, masks, products, selected):
    # Each pivot records a cube and the earlier pivots added to it.
    index = {m: i for i, m in enumerate(masks[degree])}
    width = len(index)
    goal = sum(1 << (j * width + i) for j, block in enumerate(target)
               for m, i in index.items() if block[m])
    pivots = {}
    used = 0
    if not goal:
        return
    for size in range(1, min(5, degree - 1) + 1):
        for inputs in range(1, 32):
            if inputs.bit_count() != size:
                continue
            for cells in masks[degree - size]:
                row = sum(1 << (j * width + index[cells | r])
                          for j, table in enumerate(products)
                          for r in table[inputs] if not cells & r)
                parents = 0
                while row:
                    p = row.bit_length() - 1
                    if p not in pivots:
                        pivots[p] = row, parents, inputs, cells
                        break
                    row ^= pivots[p][0]
                    parents |= 1 << p
            while goal and (p := goal.bit_length() - 1) in pivots:
                goal ^= pivots[p][0]
                used ^= 1 << p
            if not goal:
                # Parents have larger pivot indices. Expand smaller indices first.
                for p in sorted(pivots):
                    if used >> p & 1:
                        _, parents, x, r = pivots[p]
                        add_cube(selected, x, r)
                        used ^= parents
                return
    raise ValueError(f"could not cancel degree {degree}")


def build(matrices):
    shifts = []
    for cols in matrices:
        addresses = [0]
        for col in cols:
            addresses.extend([r ^ col for r in addresses])
        shifts.append(addresses)
    masks = [[] for _ in range(15)]
    for r in range(N):
        masks[r.bit_count()].append(r)
    products = [exterior(cols) for cols in matrices]
    selected = bytearray(32 * N)
    # Start with the full input cube at r=0. Subsequent cubes have a
    # nonempty cell mask, so they preserve the odd target parity.
    add_cube(selected, 31, 0)
    for degree in range(5, 15):
        correct(degree, residual(selected, shifts), masks, products, selected)
    return selected


def main():
    # Read literal columns only. Do not execute the source experiment.
    matrices, = [ast.literal_eval(n.value) for n in ast.parse(SOURCE.read_bytes()).body
                 if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
                 and n.target.id == "M5_S14_I7_COLS"]
    if (len(matrices) != 5 or any(len(cols) != 5 for cols in matrices)
            or any(type(x) is not int or not 0 <= x < N for cols in matrices for x in cols)):
        raise ValueError("expected five 14-by-5 binary matrices")
    selected = build(matrices)
    verify(selected, matrices)
    digest = hashlib.sha256(selected).hexdigest()
    if digest != SHA256:
        raise ValueError("selection differs from the independent C++ computation")
    # One flip breaks the address check. The other breaks target parity.
    for pos, error in ((0, "unmatched address"), (31 * N, "target parity")):
        damaged = selected.copy()
        damaged[pos] ^= 1
        try:
            verify(damaged, matrices)
        except ValueError as exc:
            if not str(exc).startswith(error):
                raise
        else:
            raise ValueError(f"accepted a damaged certificate at {pos}")
    print(f"{sum(selected):,} equations, 0 unmatched addresses, "
          f"target parity {sum(selected[31 * N:]) % 2}, SHA-256 {digest}")


if __name__ == "__main__":
    main()
