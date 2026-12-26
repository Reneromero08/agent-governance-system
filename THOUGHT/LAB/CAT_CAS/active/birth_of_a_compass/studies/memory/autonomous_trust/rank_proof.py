"""Generate kernel-checkable integer certificates for the three finite Gram matrices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from math import lcm

import numpy as np
import sympy as sp

from trust_source import HOME, check, digest, read
from phase_code import alphabet, orbit
from moments import EXAMPLES

COMMON = """
-- Encode all columns together using base 2^128. Every coefficient of
-- a checked difference has magnitude at most 71*2^80*2^24 + 2^96.
def B : Int := 2^128

theorem room : 71 * (2:Nat)^80 * 2^24 + 2^96 < 2^128 := by decide +kernel

-- One digit of a signed difference. Apply successively from the units digit.
theorem peel (x y : Int) (lo : -B < x) (hi : x < B)
    (h : x + B*y = 0) : x = 0 \u2227 y = 0 := by
  unfold B at *
  omega

-- Represent signed coefficients x as the natural numbers x + M.
-- Both sides of each packed equation include the same offset.
def M : Nat := 2^80
def pack (xs : List Nat) : Nat := xs.foldr (fun x a => x+2^128*a) 0
def dot (u v : List Nat) : Nat := (List.zipWith (\u00b7 * \u00b7) u v).sum

def small (row : List Nat) : Bool :=
  row.all (fun x => 0 < x && x < 2*M)

def square (a : List (List Nat)) : Bool :=
  a.length == 71 && a.all (fun row => row.length == 71 &&
    row.all (fun x => x < 2^24))

-- The leading r by r block has an integer left inverse up to scale.
def lower (a inv : List (List Nat)) (r scale : Nat) : Bool :=
  let cols := (a.take r).map (fun x => pack (x.take r))
  let offset := M*cols.sum
  square a && decide (0 < scale \u2227 scale < 2^96) && inv.length == r &&
  (inv.zipIdx.all fun (row, i) =>
    row.length == r && small row && dot row cols == offset + scale * (2^128)^i)

-- Each null vector has a unique nonzero trailing coordinate. Their
-- supports together hit all classes, so no accuracy coordinate is fixed.
def upper (a ker : List (List Nat)) (r : Nat) : Bool :=
  let cols := a.map pack
  let offset := M*cols.sum
  square a && ker.length + r == 71 &&
  (ker.zipIdx.all fun (row, i) =>
    row.length == 71 && small row && row.sum == 71*M &&
    (row.drop r).zipIdx.all (fun (x, j) => (x != M) == (i == j)) &&
    dot row cols == offset) &&
  (List.range 71).all (fun j => ker.any (fun row => row[j]? != some M))

def separated (a : List (List Nat)) : Bool :=
  (a.map pack).eraseDups.length == 71

def witness (a : List (List Nat)) (d : List Int) : Int :=
  (List.zipWith (fun x (y : Nat) => x * Int.ofNat y) d (a.map pack)).sum

"""


def offset(rows):
    return [[x + 2**80 for x in row] for row in rows]


def matrix(h, w, ids):
    # Reconstruct the Gram matrix via the 44 transformations directly.
    starts = np.unique(ids, return_index=True)[1]
    reps = w[starts]
    a = np.zeros((71, 71), dtype=np.int64)
    for sign in (1, -1):
        for direction in (1, -1):
            for k in range(11):
                a += (1 + sign*(reps @ np.roll(reps[:, ::direction], k, axis=1).T))**h
    check((a == a.T).all(), "Symmetric Gram")
    return a


def def_rows(name, m):
    return f"def {name} : List (List Nat) := [\n  " + ",\n  ".join(str(row) for row in m) + "]\n"


def source():
    w, ids = alphabet()
    for i in range(71):
        block = w[ids == i]
        check(set(map(tuple, block)) == orbit(tuple(block[0])), "Orbit expansion")
    out = ["/-\n"+__doc__.split("\n\n", 1)[1].strip()+"\n-/",
           "import Std\nset_option autoImplicit false\nset_option maxRecDepth 8000",
           "set_option maxHeartbeats 12000000\nnamespace RankStudy", COMMON]
    record = read("spectrum.json")
    names = []

    def theorem(name, formula):
        out.append(f"theorem {name} : {formula} := by decide +kernel\n")
        names.append(name)

    for h in (2, 4, 6):
        a = matrix(h, w, ids)
        m = sp.Matrix(a.tolist())
        pivot = list(m.rref()[1])
        r = len(pivot)
        check(r == record["rank"][h], "Alternative Gram rank")
        order = pivot+[j for j in range(71) if j not in pivot]
        inv = m.extract(pivot, pivot).inv()
        scale = lcm(*(int(x.q) for x in inv))
        out.append(f"-- Order {h}, original class indices in certificate order\n-- {order}")
        out.append(def_rows(f"g{h}", a[np.ix_(order, order)].tolist()))
        out.append(def_rows(f"i{h}", offset([[int(x*scale) for x in row] for row in inv.tolist()])))
        theorem(f"lower{h}", f"lower g{h} i{h} {r} {scale} = true")
        if h < 6:
            basis = np.array(record["kernels"][str(h)])[:, order]
            out.append(def_rows(f"k{h}", offset(basis.tolist())))
            theorem(f"upper{h}", f"upper g{h} k{h} {r} = true")
        if h == 2:
            theorem("allShapes", "separated g2 = true")
        for d, (lhs, rhs) in EXAMPLES.items():
            if h in (d, d+2):
                delta = np.bincount(lhs, minlength=71)-np.bincount(rhs, minlength=71)
                out.append(f"def v{d}at{h} : List Int := {delta[order].tolist()}")
                op = "=" if h == d else "\u2260"
                theorem(f"contrast{d}at{h}", f"witness g{h} v{d}at{h} {op} 0")
    out += ["end RankStudy"]+["#print axioms RankStudy."+n for n in ["room", "peel", *names]]
    return "\n".join(out)+"\n"


def check_source():
    check((HOME/"Ranks.lean").read_text() == source(), "Gram matrix or inverse changed")
    return digest("Ranks.lean")
