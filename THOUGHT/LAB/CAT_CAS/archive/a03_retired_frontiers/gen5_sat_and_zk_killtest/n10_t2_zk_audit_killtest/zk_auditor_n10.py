#!/usr/bin/env python3
"""
Prototype Automated ZK Under-Constraint Auditor (Stage N10 Track T2).

Combines:
  1. Raw Source Frontend Parsers (Circom 2.x R1CS + Plonky3 Rust AIR & LogUp)
     compiling stripped source files directly into sparse finite-field
     polynomial constraints over BN254, BabyBear, and KoalaBear.
  2. Static / Structural IR Constraint Analyzer (domain-agnostic structural
     soundness passes; no case-ID or manifest access).
  3. Concrete Algebraic / Finite-Field Witness Forgery Engine (7 general
     mathematical strategies over F_p + compiled C99 small-field accelerator
     capped at <= 4 threads) finding concrete witness pairs (w_1, w_2) with
     w_1 != w_2 satisfying 100% of polynomial & LogUp constraints.

STRICT BLINDNESS:
  - Reads ONLY `corpus_zk_bugs/blind/` (stripped sources + neutral metadata).
  - NEVER reads `ground_truth_manifest.json` or any provenance file.
  - All algebraic strategies are 100% invariant to variable/signal renaming.
"""

from __future__ import annotations

import ctypes
import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
LIB_PATH = BASE_DIR / "libff_witness_forge.so"
MAX_C_THREADS = 4


# =============================================================================
# 1. Exact Finite-Field & Sparse Multivariate Polynomial Arithmetic over F_p
# =============================================================================

def inv_mod(a: int, p: int) -> int:
    a %= p
    if a == 0:
        raise ZeroDivisionError("Inverse of zero in F_p")
    return pow(a, p - 2, p)


Monomial = Tuple[str, ...]  # sorted variable tuple; () is constant term


class PolyFp:
    """Exact sparse multivariate polynomial over F_p."""

    __slots__ = ("p", "terms")

    def __init__(self, p: int, terms: Optional[Dict[Monomial, int]] = None) -> None:
        self.p = p
        self.terms: Dict[Monomial, int] = {}
        if terms:
            for m, c in terms.items():
                c_mod = c % p
                if c_mod:
                    self.terms[m] = c_mod

    @staticmethod
    def const(p: int, c: int) -> "PolyFp":
        c_mod = c % p
        return PolyFp(p, {(): c_mod} if c_mod else {})

    @staticmethod
    def var(p: int, name: str) -> "PolyFp":
        return PolyFp(p, {(name,): 1})

    def is_zero(self) -> bool:
        return not self.terms

    def variables(self) -> Set[str]:
        out: Set[str] = set()
        for m in self.terms:
            out.update(m)
        return out

    def degree(self, var: Optional[str] = None) -> int:
        if not self.terms:
            return -1
        if var is None:
            return max(len(m) for m in self.terms)
        return max(m.count(var) for m in self.terms)

    def __add__(self, other: "PolyFp") -> "PolyFp":
        p = self.p
        res = dict(self.terms)
        for m, c in other.terms.items():
            nv = (res.get(m, 0) + c) % p
            if nv:
                res[m] = nv
            elif m in res:
                del res[m]
        return PolyFp(p, res)

    def __neg__(self) -> "PolyFp":
        p = self.p
        return PolyFp(p, {m: (p - c) % p for m, c in self.terms.items()})

    def __sub__(self, other: "PolyFp") -> "PolyFp":
        p = self.p
        res = dict(self.terms)
        for m, c in other.terms.items():
            nv = (res.get(m, 0) - c) % p
            if nv:
                res[m] = nv
            elif m in res:
                del res[m]
        return PolyFp(p, res)

    def scale(self, k: int) -> "PolyFp":
        p = self.p
        k %= p
        if k == 0:
            return PolyFp(p)
        return PolyFp(p, {m: (c * k) % p for m, c in self.terms.items()})

    def __mul__(self, other: "PolyFp") -> "PolyFp":
        p = self.p
        res: Dict[Monomial, int] = {}
        for m1, c1 in self.terms.items():
            for m2, c2 in other.terms.items():
                m = tuple(sorted(m1 + m2))
                res[m] = (res.get(m, 0) + c1 * c2) % p
        return PolyFp(p, res)

    def eval(self, vals: Dict[str, int]) -> int:
        p = self.p
        acc = 0
        for m, c in self.terms.items():
            prod = c
            for v in m:
                prod = (prod * vals[v]) % p
                if prod == 0:
                    break
            acc = (acc + prod) % p
        return acc

    def partial_eval(self, fixed: Dict[str, int]) -> "PolyFp":
        p = self.p
        res: Dict[Monomial, int] = {}
        for m, c in self.terms.items():
            coeff = c
            rem: List[str] = []
            for v in m:
                if v in fixed:
                    coeff = (coeff * fixed[v]) % p
                    if coeff == 0:
                        break
                else:
                    rem.append(v)
            if coeff:
                nm = tuple(rem)
                res[nm] = (res.get(nm, 0) + coeff) % p
        return PolyFp(p, res)

    def substitute_var(self, var: str, repl: "PolyFp") -> "PolyFp":
        """Replace variable `var` with polynomial `repl`."""
        if var not in self.variables():
            return self
        p = self.p
        acc = PolyFp(p)
        pow_cache: Dict[int, PolyFp] = {0: PolyFp.const(p, 1), 1: repl}

        def get_pow(k: int) -> PolyFp:
            if k not in pow_cache:
                pow_cache[k] = get_pow(k - 1) * repl
            return pow_cache[k]

        for m, c in self.terms.items():
            cnt = m.count(var)
            if cnt == 0:
                acc = acc + PolyFp(p, {m: c})
            else:
                rest = tuple(v for v in m if v != var)
                term_poly = PolyFp(p, {rest: c}) * get_pow(cnt)
                acc = acc + term_poly
        return acc

    def derivative_at(self, var: str, vals: Dict[str, int]) -> int:
        p = self.p
        acc = 0
        for m, c in self.terms.items():
            cnt = m.count(var)
            if cnt == 0:
                continue
            prod = (c * cnt) % p
            skipped = False
            for v in m:
                if v == var and not skipped:
                    skipped = True
                    continue
                prod = (prod * vals[v]) % p
                if prod == 0:
                    break
            acc = (acc + prod) % p
        return acc

    def as_univariate(self, var: str) -> Optional[List[int]]:
        """If polynomial depends only on `var`, return coeffs [c0, c1, ..., cd]."""
        vs = self.variables()
        if not vs.issubset({var}):
            return None
        if not self.terms:
            return []
        deg = max(len(m) for m in self.terms)
        coeffs = [0] * (deg + 1)
        for m, c in self.terms.items():
            coeffs[len(m)] = (coeffs[len(m)] + c) % self.p
        return upoly_trim(coeffs, self.p)

    def linear_pivot(self, var: str) -> Optional[Tuple[int, "PolyFp"]]:
        """If self == c * var + R(other_vars) with constant nonzero c, return (c, R)."""
        p = self.p
        c_var = 0
        rest: Dict[Monomial, int] = {}
        for m, c in self.terms.items():
            cnt = m.count(var)
            if cnt == 0:
                rest[m] = c
            elif cnt == 1 and len(m) == 1:
                c_var = (c_var + c) % p
            else:
                return None
        if c_var == 0:
            return None
        return c_var, PolyFp(p, rest)

    def rename_vars(self, mapping: Dict[str, str]) -> "PolyFp":
        res: Dict[Monomial, int] = {}
        for m, c in self.terms.items():
            nm = tuple(sorted(mapping.get(v, v) for v in m))
            res[nm] = (res.get(nm, 0) + c) % self.p
        return PolyFp(self.p, res)


# =============================================================================
# 2. Exact Univariate Polynomial Arithmetic & Cantor-Zassenhaus over F_p[t]
# =============================================================================

def upoly_trim(a: List[int], p: int) -> List[int]:
    out = [x % p for x in a]
    while out and out[-1] == 0:
        out.pop()
    return out


def upoly_add(a: List[int], b: List[int], p: int) -> List[int]:
    n = max(len(a), len(b))
    out = [((a[i] if i < len(a) else 0) + (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return upoly_trim(out, p)


def upoly_sub(a: List[int], b: List[int], p: int) -> List[int]:
    n = max(len(a), len(b))
    out = [((a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0)) % p for i in range(n)]
    return upoly_trim(out, p)


def upoly_mul(a: List[int], b: List[int], p: int) -> List[int]:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            if cb:
                out[i + j] = (out[i + j] + ca * cb) % p
    return upoly_trim(out, p)


def upoly_monic(a: List[int], p: int) -> List[int]:
    a = upoly_trim(a, p)
    if not a:
        return []
    inv_lc = inv_mod(a[-1], p)
    return [(c * inv_lc) % p for c in a]


def upoly_divmod(a: List[int], b: List[int], p: int) -> Tuple[List[int], List[int]]:
    a = upoly_trim(a, p)
    b = upoly_trim(b, p)
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    db = len(b) - 1
    if len(a) - 1 < db:
        return [], a
    inv_lc = inv_mod(b[-1], p)
    rem = list(a)
    q = [0] * (len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if i >= len(rem):
            continue
        coeff = rem[i] % p
        if coeff == 0:
            continue
        factor = (coeff * inv_lc) % p
        shift = i - db
        q[shift] = factor
        for j in range(db + 1):
            rem[shift + j] = (rem[shift + j] - factor * b[j]) % p
    return upoly_trim(q, p), upoly_trim(rem, p)


def upoly_gcd(a: List[int], b: List[int], p: int) -> List[int]:
    a = upoly_trim(a, p)
    b = upoly_trim(b, p)
    while b:
        _, r = upoly_divmod(a, b, p)
        a, b = b, r
    return upoly_monic(a, p)


def upoly_powmod(base: List[int], exp: int, mod_poly: List[int], p: int) -> List[int]:
    res = [1]
    cur = upoly_divmod(base, mod_poly, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = upoly_divmod(upoly_mul(res, cur, p), mod_poly, p)[1]
        cur = upoly_divmod(upoly_mul(cur, cur, p), mod_poly, p)[1]
        e >>= 1
    return res


def tonelli_shanks(n: int, p: int) -> Optional[int]:
    """Return r with r^2 == n (mod p), or None if non-residue."""
    n %= p
    if n == 0:
        return 0
    if p == 2:
        return n
    if pow(n, (p - 1) // 2, p) != 1:
        return None
    if p % 4 == 3:
        return pow(n, (p + 1) // 4, p)
    q = p - 1
    s = 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(n, q, p)
    r = pow(n, (q + 1) // 2, p)
    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p
    return r


def upoly_roots_fp(coeffs: List[int], p: int) -> List[int]:
    """Find all distinct roots in F_p of univariate polynomial `coeffs`."""
    f = upoly_monic(coeffs, p)
    if len(f) <= 1:
        return []
    deg = len(f) - 1
    if deg == 1:
        return [(-f[0]) % p]
    if deg == 2:
        # x^2 + b x + c = 0
        b, c = f[1], f[0]
        disc = (b * b - 4 * c) % p
        sq = tonelli_shanks(disc, p)
        if sq is None:
            return []
        inv2 = inv_mod(2, p)
        r1 = ((-b + sq) * inv2) % p
        r2 = ((-b - sq) * inv2) % p
        return [r1] if r1 == r2 else sorted([r1, r2])

    # General Cantor-Zassenhaus: g(x) = gcd(f(x), x^p - x)
    xp = upoly_powmod([0, 1], p, f, p)
    xpx = upoly_sub(xp, [0, 1], p)
    g = upoly_gcd(f, xpx, p)
    roots: List[int] = []

    def split(poly: List[int], seed_idx: int = 1) -> None:
        d = len(poly) - 1
        if d <= 0:
            return
        if d == 1:
            roots.append((-poly[0]) % p)
            return
        if d == 2:
            roots.extend(upoly_roots_fp(poly, p))
            return
        if poly[0] == 0:
            roots.append(0)
            split(poly[1:], seed_idx)
            return
        for a in range(seed_idx, seed_idx + 64):
            h = upoly_powmod([a % p, 1], (p - 1) // 2, poly, p)
            h_minus_1 = upoly_sub(h, [1], p)
            d1 = upoly_gcd(poly, h_minus_1, p)
            if 0 < len(d1) - 1 < d:
                q, _ = upoly_divmod(poly, d1, p)
                split(d1, a + 1)
                split(q, a + 1)
                return

    split(g)
    return sorted(set(roots))


# =============================================================================
# 3. Exact Linear Algebra (RREF + Nullspace) over F_p
# =============================================================================

def rref_mod(mat: List[List[int]], p: int) -> Tuple[List[List[int]], List[int]]:
    """Return (rref_matrix, pivot_cols) over F_p."""
    if not mat:
        return [], []
    m = len(mat)
    n = len(mat[0])
    A = [[x % p for x in row] for row in mat]
    pivots: List[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = -1
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv == -1:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv_pv = inv_mod(A[r][c], p)
        A[r] = [(x * inv_pv) % p for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                fac = A[i][c]
                A[i] = [(A[i][j] - fac * A[r][j]) % p for j in range(n)]
        pivots.append(c)
        r += 1
    return A, pivots


def nullspace_mod(mat: List[List[int]], n_cols: int, p: int) -> List[List[int]]:
    """Compute exact basis of ker(mat) over F_p."""
    if not mat:
        basis = []
        for c in range(n_cols):
            vec = [0] * n_cols
            vec[c] = 1
            basis.append(vec)
        return basis
    R, pivots = rref_mod(mat, p)
    piv_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    basis: List[List[int]] = []
    for fc in free_cols:
        vec = [0] * n_cols
        vec[fc] = 1
        for row_idx, pc in enumerate(pivots):
            vec[pc] = (-R[row_idx][fc]) % p
        basis.append(vec)
    return basis


# =============================================================================
# 4. Uniform Circuit IR & Raw Source Parsers (Circom + Plonky3 Rust AIR)
# =============================================================================

@dataclass
class LogUpInteraction:
    bus: str
    direction: str  # "send" | "receive"
    row: int
    tuple_exprs: List[PolyFp]
    mult_expr: PolyFp


@dataclass
class ConstraintMeta:
    poly: PolyFp
    scope: str  # "r1cs" | "all" | "first" | "last" | "transition"
    row: int = -1
    uses_next: bool = False
    raw_expr: str = ""


@dataclass
class CircuitIR:
    case_id: str
    fmt: str  # "circom" | "plonky3_air"
    field: str
    prime: int
    variables: List[str]
    fixed_inputs: Dict[str, int]
    declared_public_inputs: List[str]
    target_signals: List[str]
    honest_witness: Dict[str, int]
    constraints: List[ConstraintMeta]
    logup: List[LogUpInteraction] = field(default_factory=list)
    # AST/structural facts collected directly from source (zero leakage!)
    unconstrained_assigns: List[Tuple[str, str]] = field(default_factory=list)
    component_outputs: List[str] = field(default_factory=list)
    air_columns: List[str] = field(default_factory=list)
    trace_rows: int = 0
    air_raw_constraints: List[Tuple[str, str, bool]] = field(default_factory=list)  # (scope, expr, uses_next)
    air_bool_cols: Set[str] = field(default_factory=set)
    air_bus_sends: List[Tuple[str, List[str], str]] = field(default_factory=list)
    air_bus_recvs: List[Tuple[str, List[str], str]] = field(default_factory=list)


# --- Recursive-descent arithmetic expression parser returning PolyFp ---

TOKEN_RE = re.compile(
    r"\s*(?:(\d+)|([A-Za-z_][A-Za-z0-9_.]*)|(\+|\-|\*|\(|\)|\[|\]|,))"
)


class PolyExprParser:
    def __init__(
        self,
        text: str,
        p: int,
        var_resolver: Any,
    ) -> None:
        self.p = p
        self.var_resolver = var_resolver
        self.tokens: List[Tuple[str, str]] = []
        pos = 0
        while pos < len(text):
            if text[pos].isspace():
                pos += 1
                continue
            m = TOKEN_RE.match(text, pos)
            if not m:
                raise ValueError(f"Unexpected token at {text[pos:pos+20]!r} in {text!r}")
            if m.group(1) is not None:
                self.tokens.append(("NUM", m.group(1)))
            elif m.group(2) is not None:
                self.tokens.append(("ID", m.group(2)))
            else:
                self.tokens.append(("OP", m.group(3)))
            pos = m.end()
        self.idx = 0

    def peek(self) -> Optional[Tuple[str, str]]:
        return self.tokens[self.idx] if self.idx < len(self.tokens) else None

    def eat(self, expected: Optional[str] = None) -> Tuple[str, str]:
        tok = self.tokens[self.idx]
        if expected is not None and tok[1] != expected:
            raise ValueError(f"Expected {expected!r}, got {tok!r}")
        self.idx += 1
        return tok

    def parse(self) -> PolyFp:
        val = self.parse_add()
        if self.idx != len(self.tokens):
            raise ValueError(f"Trailing tokens: {self.tokens[self.idx:]}")
        return val

    def parse_add(self) -> PolyFp:
        left = self.parse_mul()
        while self.peek() and self.peek()[1] in ("+", "-"):
            op = self.eat()[1]
            right = self.parse_mul()
            left = (left + right) if op == "+" else (left - right)
        return left

    def parse_mul(self) -> PolyFp:
        left = self.parse_unary()
        while self.peek() and self.peek()[1] == "*":
            self.eat("*")
            right = self.parse_unary()
            left = left * right
        return left

    def parse_unary(self) -> PolyFp:
        if self.peek() and self.peek()[1] == "-":
            self.eat("-")
            return -self.parse_unary()
        if self.peek() and self.peek()[1] == "+":
            self.eat("+")
            return self.parse_unary()
        return self.parse_atom()

    def parse_atom(self) -> PolyFp:
        tok = self.peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok[0] == "NUM":
            self.eat()
            return PolyFp.const(self.p, int(tok[1]))
        if tok[1] == "(":
            self.eat("(")
            v = self.parse_add()
            self.eat(")")
            return v
        if tok[0] == "ID":
            ident = self.eat()[1]
            if self.peek() and self.peek()[1] == "[":
                self.eat("[")
                idx_poly = self.parse_add()
                self.eat("]")
                # Index must evaluate to a constant integer
                if idx_poly.variables():
                    raise ValueError(f"Non-constant array index in {ident}")
                idx_val = idx_poly.terms.get((), 0)
                return self.var_resolver(f"{ident}[{idx_val}]")
            return self.var_resolver(ident)
        raise ValueError(f"Unexpected atom {tok!r}")


def parse_circom_source(src_text: str, meta: Dict[str, Any]) -> CircuitIR:
    """Parse stripped Circom 2.x source directly into exact polynomial IR."""
    p = int(meta["prime"])

    # Extract all templates: template Name() { ... }
    templates: Dict[str, str] = {}
    template_order: List[str] = []
    pos = 0
    while True:
        m = re.search(r"template\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*\{", src_text[pos:])
        if not m:
            break
        tname = m.group(1)
        body_start = pos + m.end()
        depth = 1
        cur = body_start
        while cur < len(src_text) and depth > 0:
            if src_text[cur] == "{":
                depth += 1
            elif src_text[cur] == "}":
                depth -= 1
            cur += 1
        templates[tname] = src_text[body_start : cur - 1]
        template_order.append(tname)
        pos = cur

    main_template = template_order[-1]
    all_vars: Set[str] = set()
    constraints: List[ConstraintMeta] = []
    unconstrained_assigns: List[Tuple[str, str]] = []
    component_outputs: List[str] = []

    def expand_template(tname: str, prefix: str) -> Dict[str, List[str]]:
        body = templates[tname]
        local_vars_env: Dict[str, PolyFp] = {}
        comp_types: Dict[str, str] = {}
        outputs_declared: List[str] = []

        def sig_name(raw: str) -> str:
            if "[" in raw:
                base, rest = raw.split("[", 1)
                idx = rest.rstrip("]")
                raw_norm = f"{base}_{idx}"
            elif "." in raw:
                raw_norm = raw.replace(".", "_")
            else:
                raw_norm = raw
            return f"{prefix}{raw_norm}"

        def resolve_ident(ident: str) -> PolyFp:
            if ident in local_vars_env:
                return local_vars_env[ident]
            if "[" in ident:
                base, rest = ident.split("[", 1)
                idx = rest.rstrip("]")
                full = sig_name(f"{base}_{idx}")
                all_vars.add(full)
                return PolyFp.var(p, full)
            full = sig_name(ident)
            all_vars.add(full)
            return PolyFp.var(p, full)

        def parse_expr(expr_str: str) -> PolyFp:
            return PolyExprParser(expr_str.strip(), p, resolve_ident).parse()

        # Tokenize statements including simple `for (var i = 0; i < N; i++) { ... }`
        def split_statements(code: str) -> List[str]:
            stmts: List[str] = []
            i = 0
            n = len(code)
            while i < n:
                while i < n and code[i].isspace():
                    i += 1
                if i >= n:
                    break
                if code[i:].startswith("for"):
                    m_for = re.match(r"for\s*\([^)]*\)\s*\{", code[i:])
                    if m_for:
                        start = i
                        cur = i + m_for.end()
                        depth = 1
                        while cur < n and depth > 0:
                            if code[cur] == "{":
                                depth += 1
                            elif code[cur] == "}":
                                depth -= 1
                            cur += 1
                        stmts.append(code[start:cur].strip())
                        i = cur
                        continue
                semi = code.find(";", i)
                if semi == -1:
                    tail = code[i:].strip()
                    if tail:
                        stmts.append(tail)
                    break
                stmts.append(code[i:semi].strip())
                i = semi + 1
            return stmts

        def exec_stmt(st: str) -> None:
            if not st:
                return
            if st.startswith("for"):
                m_for = re.match(
                    r"for\s*\(\s*var\s+([A-Za-z_]\w*)\s*=\s*(\d+)\s*;\s*\1\s*<\s*(\d+)\s*;\s*\1\+\+\s*\)\s*\{(.*)\}\s*$",
                    st,
                    re.S,
                )
                if not m_for:
                    raise ValueError(f"Unsupported for loop: {st}")
                ivar = m_for.group(1)
                lo, hi = int(m_for.group(2)), int(m_for.group(3))
                inner_stmts = split_statements(m_for.group(4))
                for iv in range(lo, hi):
                    local_vars_env[ivar] = PolyFp.const(p, iv)
                    for ist in inner_stmts:
                        exec_stmt(ist)
                local_vars_env.pop(ivar, None)
                return

            # signal declaration
            m_sig = re.match(r"signal\s+(?:(input|output)\s+)?([A-Za-z_]\w*)(?:\[(\d+)\])?$", st)
            if m_sig:
                kind, sname, arr_len = m_sig.group(1), m_sig.group(2), m_sig.group(3)
                if arr_len:
                    for k in range(int(arr_len)):
                        fn = sig_name(f"{sname}_{k}")
                        all_vars.add(fn)
                        if kind == "output":
                            outputs_declared.append(fn)
                else:
                    fn = sig_name(sname)
                    all_vars.add(fn)
                    if kind == "output":
                        outputs_declared.append(fn)
                return

            # component instantiation
            m_comp = re.match(r"component\s+([A-Za-z_]\w*)\s*=\s*([A-Za-z_]\w*)\s*\(\s*\)$", st)
            if m_comp:
                cname, tsub = m_comp.group(1), m_comp.group(2)
                comp_types[cname] = tsub
                sub_info = expand_template(tsub, f"{prefix}{cname}_")
                component_outputs.extend(sub_info["outputs"])
                return

            # var declaration
            m_var = re.match(r"var\s+([A-Za-z_]\w*)\s*=\s*(.+)$", st)
            if m_var:
                vname, rhs = m_var.group(1), m_var.group(2)
                local_vars_env[vname] = parse_expr(rhs)
                return

            # var += expr
            if "+=" in st:
                lhs, rhs = st.split("+=", 1)
                vname = lhs.strip()
                local_vars_env[vname] = local_vars_env[vname] + parse_expr(rhs)
                return

            # <-- unconstrained assignment
            if "<--" in st:
                lhs, rhs = st.split("<--", 1)
                lhs_s = lhs.strip()
                if "[" in lhs_s:
                    base, rest = lhs_s.split("[", 1)
                    idx_expr = rest.rstrip("]")
                    idx_val = parse_expr(idx_expr).terms.get((), 0)
                    full_lhs = sig_name(f"{base}_{idx_val}")
                else:
                    full_lhs = sig_name(lhs_s)
                all_vars.add(full_lhs)
                unconstrained_assigns.append((full_lhs, rhs.strip()))
                return

            # <== assign and constrain
            if "<==" in st:
                lhs, rhs = st.split("<==", 1)
                poly = parse_expr(lhs) - parse_expr(rhs)
                constraints.append(ConstraintMeta(poly=poly, scope="r1cs", raw_expr=st))
                return

            # === constraint
            if "===" in st:
                lhs, rhs = st.split("===", 1)
                poly = parse_expr(lhs) - parse_expr(rhs)
                constraints.append(ConstraintMeta(poly=poly, scope="r1cs", raw_expr=st))
                return

            # var = expr
            if "=" in st:
                lhs, rhs = st.split("=", 1)
                vname = lhs.strip()
                local_vars_env[vname] = parse_expr(rhs)
                return

            raise ValueError(f"Unrecognized Circom statement: {st!r}")

        for st in split_statements(body):
            exec_stmt(st)
        return {"outputs": outputs_declared}

    expand_template(main_template, "")

    fixed_inputs = {k: int(v) % p for k, v in meta["fixed_inputs"].items()}
    honest_witness = {k: int(v) % p for k, v in meta["honest_witness"].items()}
    all_vars.update(honest_witness.keys())
    all_vars.update(fixed_inputs.keys())

    return CircuitIR(
        case_id=meta["case_id"],
        fmt="circom",
        field=meta["field"],
        prime=p,
        variables=sorted(all_vars),
        fixed_inputs=fixed_inputs,
        declared_public_inputs=list(meta["declared_public_inputs"]),
        target_signals=list(meta["target_signals"]),
        honest_witness=honest_witness,
        constraints=constraints,
        unconstrained_assigns=unconstrained_assigns,
        component_outputs=component_outputs,
    )


def parse_plonky3_air_source(src_text: str, meta: Dict[str, Any]) -> CircuitIR:
    """Parse stripped Plonky3 Rust AIR source directly into unrolled polynomial + LogUp IR."""
    p = int(meta["prime"])
    T = int(meta["trace_rows"])

    # Extract column names from `pub struct ...Cols<T> { pub col: T, ... }`
    m_cols = re.search(r"pub\s+struct\s+\w+Cols<T>\s*\{(.*?)\}", src_text, re.S)
    if not m_cols:
        raise ValueError("Missing *Cols<T> struct in AIR source")
    air_cols = re.findall(r"pub\s+([A-Za-z_]\w*)\s*:", m_cols.group(1))

    # Extract `fn eval(&self, builder: &mut AB) { ... }`
    m_eval = re.search(r"fn\s+eval\s*\([^)]*\)\s*\{", src_text)
    if not m_eval:
        raise ValueError("Missing fn eval() in AIR source")
    start = m_eval.end()
    depth = 1
    cur = start
    while cur < len(src_text) and depth > 0:
        if src_text[cur] == "{":
            depth += 1
        elif src_text[cur] == "}":
            depth -= 1
        cur += 1
    eval_body = src_text[start : cur - 1]

    all_vars: Set[str] = set()
    for col in air_cols:
        for r in range(T):
            all_vars.add(f"{col}_r{r}")

    constraints: List[ConstraintMeta] = []
    logup: List[LogUpInteraction] = []
    air_raw_constraints: List[Tuple[str, str, bool]] = []
    air_bool_cols: Set[str] = set()
    air_bus_sends: List[Tuple[str, List[str], str]] = []
    air_bus_recvs: List[Tuple[str, List[str], str]] = []

    def parse_air_expr_at_row(expr_str: str, row: int) -> PolyFp:
        def resolve_ident(ident: str) -> PolyFp:
            if ident.startswith("local."):
                col = ident.split(".", 1)[1]
                vname = f"{col}_r{row}"
                all_vars.add(vname)
                return PolyFp.var(p, vname)
            if ident.startswith("next."):
                col = ident.split(".", 1)[1]
                vname = f"{col}_r{(row + 1) % T}"
                all_vars.add(vname)
                return PolyFp.var(p, vname)
            raise ValueError(f"Unknown AIR identifier {ident!r} in {expr_str!r}")

        return PolyExprParser(expr_str.strip(), p, resolve_ident).parse()

    # Split statements by `;`
    raw_stmts = [s.strip() for s in eval_body.split(";") if s.strip()]
    for st in raw_stmts:
        if st.startswith("let "):
            continue

        # builder.assert_bool(expr)
        m_bool = re.match(r"builder\.assert_bool\((.*)\)$", st, re.S)
        if m_bool:
            expr = m_bool.group(1).strip()
            uses_next = "next." in expr
            air_raw_constraints.append(("all", f"({expr}) * (1 - ({expr}))", uses_next))
            if expr.startswith("local.") and "." not in expr[6:]:
                air_bool_cols.add(expr[6:])
            for r in range(T):
                ep = parse_air_expr_at_row(expr, r)
                poly = ep * (PolyFp.const(p, 1) - ep)
                constraints.append(
                    ConstraintMeta(poly=poly, scope="all", row=r, uses_next=uses_next, raw_expr=st)
                )
            continue

        # builder.assert_zero(expr)
        m_az = re.match(r"builder\.assert_zero\((.*)\)$", st, re.S)
        if m_az:
            expr = m_az.group(1).strip()
            uses_next = "next." in expr
            air_raw_constraints.append(("all", expr, uses_next))
            for r in range(T):
                poly = parse_air_expr_at_row(expr, r)
                constraints.append(
                    ConstraintMeta(poly=poly, scope="all", row=r, uses_next=uses_next, raw_expr=st)
                )
            continue

        # builder.when_first_row().assert_zero(expr)
        m_wf = re.match(r"builder\.when_first_row\(\)\.assert_zero\((.*)\)$", st, re.S)
        if m_wf:
            expr = m_wf.group(1).strip()
            uses_next = "next." in expr
            air_raw_constraints.append(("first", expr, uses_next))
            poly = parse_air_expr_at_row(expr, 0)
            constraints.append(
                ConstraintMeta(poly=poly, scope="first", row=0, uses_next=uses_next, raw_expr=st)
            )
            continue

        # builder.when_last_row().assert_zero(expr)
        m_wl = re.match(r"builder\.when_last_row\(\)\.assert_zero\((.*)\)$", st, re.S)
        if m_wl:
            expr = m_wl.group(1).strip()
            uses_next = "next." in expr
            air_raw_constraints.append(("last", expr, uses_next))
            poly = parse_air_expr_at_row(expr, T - 1)
            constraints.append(
                ConstraintMeta(poly=poly, scope="last", row=T - 1, uses_next=uses_next, raw_expr=st)
            )
            continue

        # builder.when_transition().assert_zero(expr)
        m_wt = re.match(r"builder\.when_transition\(\)\.assert_zero\((.*)\)$", st, re.S)
        if m_wt:
            expr = m_wt.group(1).strip()
            uses_next = "next." in expr
            air_raw_constraints.append(("transition", expr, uses_next))
            for r in range(T - 1):
                poly = parse_air_expr_at_row(expr, r)
                constraints.append(
                    ConstraintMeta(poly=poly, scope="transition", row=r, uses_next=uses_next, raw_expr=st)
                )
            continue

        # builder.send("bus", [e1, ...], mult) / builder.receive(...)
        m_bus = re.match(
            r'builder\.(send|receive)\(\s*"([^"]+)"\s*,\s*\[(.*?)\]\s*,\s*(.+)\)$',
            st,
            re.S,
        )
        if m_bus:
            direction = m_bus.group(1)
            bus_name = m_bus.group(2)
            tuple_strs = [x.strip() for x in m_bus.group(3).split(",") if x.strip()]
            mult_str = m_bus.group(4).strip()
            if direction == "send":
                air_bus_sends.append((bus_name, tuple_strs, mult_str))
            else:
                air_bus_recvs.append((bus_name, tuple_strs, mult_str))
            for r in range(T):
                t_exprs = [parse_air_expr_at_row(ts, r) for ts in tuple_strs]
                m_expr = parse_air_expr_at_row(mult_str, r)
                logup.append(
                    LogUpInteraction(
                        bus=bus_name,
                        direction=direction,
                        row=r,
                        tuple_exprs=t_exprs,
                        mult_expr=m_expr,
                    )
                )
            continue

        raise ValueError(f"Unrecognized Plonky3 AIR statement: {st!r}")

    fixed_inputs = {k: int(v) % p for k, v in meta["fixed_inputs"].items()}
    honest_witness = {k: int(v) % p for k, v in meta["honest_witness"].items()}
    all_vars.update(honest_witness.keys())
    all_vars.update(fixed_inputs.keys())

    return CircuitIR(
        case_id=meta["case_id"],
        fmt="plonky3_air",
        field=meta["field"],
        prime=p,
        variables=sorted(all_vars),
        fixed_inputs=fixed_inputs,
        declared_public_inputs=list(meta["declared_public_inputs"]),
        target_signals=list(meta["target_signals"]),
        honest_witness=honest_witness,
        constraints=constraints,
        logup=logup,
        air_columns=air_cols,
        trace_rows=T,
        air_raw_constraints=air_raw_constraints,
        air_bool_cols=air_bool_cols,
        air_bus_sends=air_bus_sends,
        air_bus_recvs=air_bus_recvs,
    )


def load_blind_case(blind_dir: Path, case_id: str) -> CircuitIR:
    meta = json.loads((blind_dir / f"{case_id}.meta.json").read_text(encoding="utf-8"))
    src_text = (blind_dir / meta["source_file"]).read_text(encoding="utf-8")
    if meta["format"] == "circom":
        return parse_circom_source(src_text, meta)
    elif meta["format"] == "plonky3_air":
        return parse_plonky3_air_source(src_text, meta)
    raise ValueError(f"Unknown format: {meta['format']}")


# =============================================================================
# 5. C99 Small-Field Accelerator Binding (<= 4 threads)
# =============================================================================

class CSmallFieldLib:
    def __init__(self, lib_path: Path = LIB_PATH) -> None:
        self.lib = None
        if lib_path.exists():
            lib = ctypes.CDLL(str(lib_path))
            lib.verify_logup_sz_c.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
            ]
            lib.verify_logup_sz_c.restype = ctypes.c_int

            lib.search_smallfield_counterexample_c.argtypes = [
                ctypes.c_uint64,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.search_smallfield_counterexample_c.restype = ctypes.c_int
            self.lib = lib

    def verify_logup_sz(
        self,
        p: int,
        send_tuples: List[Tuple[int, ...]],
        send_mults: List[int],
        recv_tuples: List[Tuple[int, ...]],
        recv_mults: List[int],
        n_trials: int = 2048,
        n_threads: int = MAX_C_THREADS,
        seed: int = 0xCAFEBABE12345678,
    ) -> int:
        if self.lib is None or p >= (1 << 32) or not send_tuples or not recv_tuples:
            return 0
        tlen = len(send_tuples[0])
        flat_s = [x % p for tup in send_tuples for x in tup]
        flat_r = [x % p for tup in recv_tuples for x in tup]
        s_arr = (ctypes.c_uint64 * len(flat_s))(*flat_s)
        sm_arr = (ctypes.c_uint64 * len(send_mults))(*[m % p for m in send_mults])
        r_arr = (ctypes.c_uint64 * len(flat_r))(*flat_r)
        rm_arr = (ctypes.c_uint64 * len(recv_mults))(*[m % p for m in recv_mults])
        return int(
            self.lib.verify_logup_sz_c(
                ctypes.c_uint64(p),
                ctypes.c_int(tlen),
                ctypes.c_int(len(send_tuples)),
                s_arr,
                sm_arr,
                ctypes.c_int(len(recv_tuples)),
                r_arr,
                rm_arr,
                ctypes.c_int(n_trials),
                ctypes.c_int(min(n_threads, MAX_C_THREADS)),
                ctypes.c_uint64(seed),
            )
        )

    def search_counterexample(
        self,
        ir: CircuitIR,
        total_samples: int = 120000,
        n_threads: int = MAX_C_THREADS,
        seed: int = 0x1337C0DE20261204,
    ) -> Optional[Dict[str, int]]:
        if self.lib is None or ir.prime >= (1 << 32):
            return None
        p = ir.prime
        var_to_idx = {v: i for i, v in enumerate(ir.variables)}
        n_vars = len(ir.variables)

        poly_offsets: List[int] = [0]
        term_coeffs: List[int] = []
        term_var_offsets: List[int] = [0]
        term_vars: List[int] = []

        for cm in ir.constraints:
            for mon, coeff in cm.poly.terms.items():
                term_coeffs.append(coeff % p)
                for vn in mon:
                    term_vars.append(var_to_idx[vn])
                term_var_offsets.append(len(term_vars))
            poly_offsets.append(len(term_coeffs))

        w1_list = [ir.honest_witness.get(v, 0) % p for v in ir.variables]
        fixed_set = set(ir.fixed_inputs.keys())
        free_idxs = [var_to_idx[v] for v in ir.variables if v not in fixed_set]
        target_idxs = [var_to_idx[v] for v in ir.target_signals if v in var_to_idx]
        if not free_idxs or not target_idxs:
            return None

        c_po = (ctypes.c_int * len(poly_offsets))(*poly_offsets)
        c_tc = (ctypes.c_uint64 * max(1, len(term_coeffs)))(*(term_coeffs or [0]))
        c_tvo = (ctypes.c_int * len(term_var_offsets))(*term_var_offsets)
        c_tv = (ctypes.c_int * max(1, len(term_vars)))(*(term_vars or [0]))
        c_w1 = (ctypes.c_uint64 * n_vars)(*w1_list)
        c_free = (ctypes.c_int * len(free_idxs))(*free_idxs)
        c_targ = (ctypes.c_int * len(target_idxs))(*target_idxs)
        c_out = (ctypes.c_uint64 * n_vars)()

        found = int(
            self.lib.search_smallfield_counterexample_c(
                ctypes.c_uint64(p),
                ctypes.c_int(n_vars),
                ctypes.c_int(len(ir.constraints)),
                c_po,
                c_tc,
                c_tvo,
                c_tv,
                c_w1,
                ctypes.c_int(len(free_idxs)),
                c_free,
                ctypes.c_int(len(target_idxs)),
                c_targ,
                ctypes.c_int(total_samples),
                ctypes.c_int(min(n_threads, MAX_C_THREADS)),
                ctypes.c_uint64(seed),
                c_out,
            )
        )
        if not found:
            return None
        return {v: int(c_out[i]) for i, v in enumerate(ir.variables)}


# =============================================================================
# 6. Static / Structural IR Constraint Analyzer (Engine 1)
# =============================================================================

def detect_boolean_vars(ir: CircuitIR) -> Set[str]:
    """Identify variables with exact boolean constraint v*(v-1) == 0 (or -v^2 + v == 0)."""
    p = ir.prime
    bools: Set[str] = set()
    for cm in ir.constraints:
        vs = cm.poly.variables()
        if len(vs) != 1:
            continue
        v = next(iter(vs))
        uni = cm.poly.as_univariate(v)
        if uni and len(uni) == 3 and uni[0] == 0 and (uni[1] + uni[2]) % p == 0:
            bools.add(v)
    return bools


def detect_bit_decompositions(ir: CircuitIR, bool_vars: Set[str]) -> List[Tuple[str, List[str]]]:
    """
    Find exact binary-decomposition equations:
      sum_{i=0}^{k-1} 2^i * b_i - X == 0   (up to nonzero scalar factor)
    where all b_i are boolean-constrained and X is a single variable (or constant).
    """
    p = ir.prime
    found: List[Tuple[str, List[str]]] = []
    for cm in ir.constraints:
        poly = cm.poly
        if poly.degree() != 1:
            continue
        # Look for variables with coeffs proportional to 2^i
        if () in poly.terms:
            continue
        # Separate bool vars from non-bool vars
        b_terms: List[Tuple[str, int]] = []
        non_b: List[Tuple[str, int]] = []
        for m, c in poly.terms.items():
            v = m[0]
            if v in bool_vars:
                b_terms.append((v, c))
            else:
                non_b.append((v, c))
        if len(non_b) != 1 or len(b_terms) < 2:
            continue
        target_var, tc = non_b[0]
        # Scale so target_var has coeff -1 (i.e. sum c_i b_i - target_var == 0)
        scale = (-inv_mod(tc, p)) % p
        pow2_map: Dict[int, str] = {}
        ok = True
        for bv, bc in b_terms:
            sc = (bc * scale) % p
            # Check if sc is a power of 2 < 2^300
            if sc > 0 and (sc & (sc - 1)) == 0:
                bit_pos = sc.bit_length() - 1
                if bit_pos in pow2_map:
                    ok = False
                    break
                pow2_map[bit_pos] = bv
            else:
                ok = False
                break
        if ok and len(pow2_map) == len(b_terms):
            k = len(pow2_map)
            if all(i in pow2_map for i in range(k)):
                ordered = [pow2_map[i] for i in range(k)]
                found.append((target_var, ordered))
    return found


def run_static_analyzer(ir: CircuitIR) -> List[Dict[str, Any]]:
    """General structural/static soundness passes (comparable to Circomspect + AIR lints)."""
    warnings: List[Dict[str, Any]] = []
    constrained_vars: Set[str] = set()
    for cm in ir.constraints:
        constrained_vars.update(cm.poly.variables())
    logup_vars: Set[str] = set()
    for lu in ir.logup:
        for te in lu.tuple_exprs:
            logup_vars.update(te.variables())
        logup_vars.update(lu.mult_expr.variables())
    active_vars = constrained_vars | logup_vars
    bool_vars = detect_boolean_vars(ir)
    bit_decomps = detect_bit_decompositions(ir, bool_vars)
    range_checked_vars = {x for x, _ in bit_decomps}

    # Rule S1: Unconstrained <-- assignments (never appear in any constraint)
    for sig, rhs in ir.unconstrained_assigns:
        if sig not in active_vars:
            warnings.append({
                "rule": "STATIC_UNCONSTRAINED_ASSIGNMENT",
                "signal": sig,
                "detail": f"Signal `{sig}` assigned via <-- ({rhs}) never appears in any constraint.",
            })
        elif any(op in rhs for op in ("/", "\\", "%")):
            # Circomspect-style division/quotient hint caution warning
            warnings.append({
                "rule": "STATIC_UNCONSTRAINED_HINT_DIVISION",
                "signal": sig,
                "detail": f"Signal `{sig}` uses non-polynomial <-- hint `{rhs}`; verify full algebraic binding.",
            })

    # Rule S2: Unused component outputs
    # A component output should appear in at least one constraint outside its own prefix
    for cout in ir.component_outputs:
        prefix = cout.rsplit("_", 1)[0] + "_"
        used_outside = False
        for cm in ir.constraints:
            vs = cm.poly.variables()
            if cout in vs:
                # Check if constraint binds cout to a constant or to a non-prefix signal
                if len(vs) == 1 or any(not v.startswith(prefix) for v in vs):
                    used_outside = True
                    break
        if not used_outside:
            warnings.append({
                "rule": "STATIC_UNUSED_COMPONENT_OUTPUT",
                "signal": cout,
                "detail": f"Subcomponent output `{cout}` is never constrained in the parent circuit.",
            })

    # Rule S3: Unconstrained declared public inputs
    for pub in ir.declared_public_inputs:
        if pub not in active_vars:
            warnings.append({
                "rule": "STATIC_UNCONSTRAINED_PUBLIC_INPUT",
                "signal": pub,
                "detail": f"Declared public input `{pub}` does not appear in any constraint or bus interaction.",
            })

    # Rule S4: Bit-decomposition alias risk (2^k > p)
    for target_var, bits in bit_decomps:
        if (1 << len(bits)) > ir.prime:
            warnings.append({
                "rule": "STATIC_BIT_DECOMP_ALIAS_RISK",
                "signal": target_var,
                "detail": f"{len(bits)}-bit decomposition of `{target_var}` satisfies 2^{len(bits)} > p without AliasCheck.",
            })

    # Rule S5: Unconstrained / non-boolean selector used as multiplicative gate
    if ir.fmt == "circom":
        for cm in ir.constraints:
            for m in cm.poly.terms:
                if len(m) == 2 and m[0] != m[1]:
                    for v in m:
                        if v in ir.target_signals and v not in bool_vars and v not in range_checked_vars:
                            if "(1 -" in cm.raw_expr or "inR - inL" in cm.raw_expr or "*" in cm.raw_expr:
                                pass
    elif ir.fmt == "plonky3_air":
        # Rule S6: Row-local constraint mistakenly inside when_transition (leaves last row unguarded)
        for scope, expr, uses_next in ir.air_raw_constraints:
            if scope == "transition" and not uses_next:
                warnings.append({
                    "rule": "STATIC_AIR_ROW_LOCAL_IN_TRANSITION",
                    "signal": expr,
                    "detail": f"Transition constraint `{expr}` does not reference `next.*`, leaving the last row unconstrained.",
                })

        # Rule S7: Missing when_first_row boundary anchor on recurrent state columns
        first_row_cols: Set[str] = set()
        trans_state_cols: Set[str] = set()
        for scope, expr, uses_next in ir.air_raw_constraints:
            if scope == "first":
                first_row_cols.update(re.findall(r"local\.([A-Za-z_]\w*)", expr))
            elif scope == "transition" and uses_next:
                loc_c = set(re.findall(r"local\.([A-Za-z_]\w*)", expr))
                nxt_c = set(re.findall(r"next\.([A-Za-z_]\w*)", expr))
                trans_state_cols.update(loc_c & nxt_c)
        for col in sorted(trans_state_cols):
            # Ignore pure boolean/selector columns that aren't state accumulators
            if col in ir.air_bool_cols:
                continue
            # Ignore fixed input columns
            if f"{col}_r0" in ir.fixed_inputs:
                continue
            if col not in first_row_cols:
                warnings.append({
                    "rule": "STATIC_AIR_MISSING_FIRST_ROW_ANCHOR",
                    "signal": col,
                    "detail": f"Recurrent AIR column `{col}` links local/next rows without a when_first_row anchor.",
                })

        # Rule S8: Non-boolean gating expression `(1 - local.col)` without assert_bool(col)
        for scope, expr, _ in ir.air_raw_constraints:
            for col in re.findall(r"\(\s*1\s*-\s*local\.([A-Za-z_]\w*)\s*\)", expr):
                if col not in ir.air_bool_cols and f"{col}_r0" not in ir.fixed_inputs:
                    warnings.append({
                        "rule": "STATIC_AIR_SELECTOR_MISSING_BOOL",
                        "signal": col,
                        "detail": f"Gating column `{col}` used as (1 - local.{col}) lacks assert_bool({col}).",
                    })

        # Rule S9: Padding-row leakage -- column gated by `local.sel * (...)` used unguarded in transition
        gated_cols: Dict[str, Set[str]] = defaultdict(set)
        for scope, expr, _ in ir.air_raw_constraints:
            m_gate = re.match(r"local\.([A-Za-z_]\w*)\s*\*\s*\((.+)\)$", expr.strip())
            if m_gate:
                sel = m_gate.group(1)
                inner_cols = set(re.findall(r"local\.([A-Za-z_]\w*)", m_gate.group(2)))
                for ic in inner_cols:
                    if ic != sel and f"{ic}_r0" not in ir.fixed_inputs:
                        gated_cols[sel].add(ic)
        for sel, gcols in gated_cols.items():
            for scope, expr, _ in ir.air_raw_constraints:
                if scope == "transition":
                    for gc in gcols:
                        if f"local.{gc}" in expr and f"local.{sel}" not in expr:
                            warnings.append({
                                "rule": "STATIC_AIR_PADDING_ROW_LEAKAGE",
                                "signal": gc,
                                "detail": f"Column `{gc}` is only constrained when `{sel}=1` but enters transition `{expr}` unguarded.",
                            })

        # Rule S10: LogUp send multiplicity not guaranteed boolean/constant
        for bus, tup, m_str in ir.air_bus_sends:
            m_col_match = re.match(r"local\.([A-Za-z_]\w*)$", m_str.strip())
            if m_col_match:
                mcol = m_col_match.group(1)
                if mcol not in ir.air_bool_cols and f"{mcol}_r0" not in ir.fixed_inputs:
                    # Check if equated linearly to a bool col: `local.mcol - local.boolcol`
                    bound_to_bool = False
                    for _, expr, _ in ir.air_raw_constraints:
                        for bc in ir.air_bool_cols:
                            if expr.replace(" ", "") in (
                                f"local.{mcol}-local.{bc}",
                                f"local.{bc}-local.{mcol}",
                            ):
                                bound_to_bool = True
                    if not bound_to_bool:
                        warnings.append({
                            "rule": "STATIC_LOGUP_UNCONSTRAINED_MULTIPLICITY",
                            "signal": mcol,
                            "detail": f"LogUp bus `{bus}` send multiplicity `{mcol}` is not constrained to boolean/selector.",
                        })

        # Rule S11: Missing branch constraint for boolean selector in partition `s1 + s2 - 1`
        for scope, expr, _ in ir.air_raw_constraints:
            m_part = re.match(r"local\.([A-Za-z_]\w*)\s*\+\s*local\.([A-Za-z_]\w*)\s*-\s*1$", expr.strip())
            if m_part:
                s1, s2 = m_part.group(1), m_part.group(2)
                for s in (s1, s2):
                    gated_uses = sum(
                        1 for _, e2, _ in ir.air_raw_constraints
                        if f"local.{s} *" in e2 or f"local.{s}*" in e2
                    )
                    if gated_uses == 0:
                        warnings.append({
                            "rule": "STATIC_AIR_ORPHAN_SELECTOR_BRANCH",
                            "signal": s,
                            "detail": f"Partition selector `{s}` never gates any constraint branch.",
                        })

    # Deduplicate warnings
    seen = set()
    dedup = []
    for w in warnings:
        key = (w["rule"], w["signal"])
        if key not in seen:
            seen.add(key)
            dedup.append(w)
    return dedup


# =============================================================================
# 7. Exact LogUp Balance Verifier & General Algebraic Witness Forgery Engine
# =============================================================================

def verify_logup_exact(
    ir: CircuitIR,
    witness: Dict[str, int],
    c_lib: Optional[CSmallFieldLib] = None,
) -> Tuple[bool, Dict[str, int]]:
    """
    Verify exact LogUp multiset rational-function identity over F_p(alpha, gamma):
      For every bus, for every distinct evaluated tuple tau,
        sum_{send: tuple==tau} mult == sum_{recv: tuple==tau} mult  (mod p).
    For 31-bit primes (BabyBear/KoalaBear), also cross-check via C99 Schwartz-Zippel.
    """
    if not ir.logup:
        return True, {}
    p = ir.prime
    by_bus: Dict[str, Tuple[List[LogUpInteraction], List[LogUpInteraction]]] = defaultdict(lambda: ([], []))
    for lu in ir.logup:
        if lu.direction == "send":
            by_bus[lu.bus][0].append(lu)
        else:
            by_bus[lu.bus][1].append(lu)

    sz_stats: Dict[str, int] = {}
    for bus, (sends, recvs) in by_bus.items():
        balance: Dict[Tuple[int, ...], int] = defaultdict(int)
        s_tups: List[Tuple[int, ...]] = []
        s_mults: List[int] = []
        r_tups: List[Tuple[int, ...]] = []
        r_mults: List[int] = []

        for s in sends:
            tup = tuple(e.eval(witness) % p for e in s.tuple_exprs)
            m = s.mult_expr.eval(witness) % p
            s_tups.append(tup)
            s_mults.append(m)
            if m:
                balance[tup] = (balance[tup] + m) % p

        for r in recvs:
            tup = tuple(e.eval(witness) % p for e in r.tuple_exprs)
            m = r.mult_expr.eval(witness) % p
            r_tups.append(tup)
            r_mults.append(m)
            if m:
                balance[tup] = (balance[tup] - m) % p

        if any(v % p != 0 for v in balance.values()):
            return False, sz_stats

        if c_lib is not None and p < (1 << 32):
            checked = c_lib.verify_logup_sz(p, s_tups, s_mults, r_tups, r_mults, n_trials=2048)
            if checked < 0:
                return False, sz_stats
            sz_stats[bus] = checked

    return True, sz_stats


def verify_witness_against_ir(
    ir: CircuitIR,
    cand: Dict[str, int],
    c_lib: Optional[CSmallFieldLib] = None,
    allow_unconstrained_pub_flip: Optional[str] = None,
) -> Tuple[bool, str, Dict[str, int]]:
    """Independently check every constraint, fixed input, target divergence, and LogUp bus."""
    p = ir.prime
    # 1. Fixed inputs match w1
    for fk, fv in ir.fixed_inputs.items():
        if fk == allow_unconstrained_pub_flip:
            continue
        if cand.get(fk, -1) % p != fv % p:
            return False, f"fixed_input_mismatch:{fk}", {}

    # 2. All polynomial constraints vanish mod p
    for idx, cm in enumerate(ir.constraints):
        if cm.poly.eval(cand) % p != 0:
            return False, f"constraint_failed:{idx}", {}

    # 3. Exact LogUp balance (+ C99 Schwartz-Zippel on 31-bit fields)
    lu_ok, sz_stats = verify_logup_exact(ir, cand, c_lib=c_lib)
    if not lu_ok:
        return False, "logup_mismatch", sz_stats

    # 4. Must differ from honest witness on a target signal (or unconstrained public input)
    if allow_unconstrained_pub_flip is not None:
        if cand[allow_unconstrained_pub_flip] % p == ir.honest_witness[allow_unconstrained_pub_flip] % p:
            return False, "no_pub_flip", sz_stats
        return True, "ok_unconstrained_public_input", sz_stats

    if not any(cand[t] % p != ir.honest_witness[t] % p for t in ir.target_signals):
        return False, "no_target_divergence", sz_stats

    return True, "ok", sz_stats


def solve_logup_recv_mults(ir: CircuitIR, cand: Dict[str, int]) -> bool:
    """
    If a LogUp bus has unconstrained single-variable `recv_mult` columns on table rows,
    compute exact `recv_mult` values balancing the active `send` tuples.
    Returns True if all buses balance (or if no LogUp exists).
    """
    if not ir.logup:
        return True
    p = ir.prime
    by_bus: Dict[str, Tuple[List[LogUpInteraction], List[LogUpInteraction]]] = defaultdict(lambda: ([], []))
    for lu in ir.logup:
        if lu.direction == "send":
            by_bus[lu.bus][0].append(lu)
        else:
            by_bus[lu.bus][1].append(lu)

    for bus, (sends, recvs) in by_bus.items():
        demand: Dict[Tuple[int, ...], int] = defaultdict(int)
        for s in sends:
            tup = tuple(e.eval(cand) % p for e in s.tuple_exprs)
            m = s.mult_expr.eval(cand) % p
            if m:
                demand[tup] = (demand[tup] + m) % p
        demand = {k: v for k, v in demand.items() if v != 0}

        # Map available table tuples to single recv_mult variable
        recv_var_by_tup: Dict[Tuple[int, ...], List[str]] = defaultdict(list)
        all_recv_vars: List[str] = []
        for r in recvs:
            tup = tuple(e.eval(cand) % p for e in r.tuple_exprs)
            mvars = list(r.mult_expr.variables())
            if len(mvars) == 1 and r.mult_expr.degree() == 1 and () not in r.mult_expr.terms:
                mv = mvars[0]
                if mv not in ir.fixed_inputs:
                    recv_var_by_tup[tup].append(mv)
                    all_recv_vars.append(mv)

        if not all_recv_vars:
            # Recv mults are fixed; just verify exact match
            ok, _ = verify_logup_exact(ir, cand, c_lib=None)
            if not ok:
                return False
            continue

        # Zero all recv mults first, then allocate exact demand
        for mv in all_recv_vars:
            cand[mv] = 0
        for tup, need in demand.items():
            if tup not in recv_var_by_tup:
                return False
            mv = recv_var_by_tup[tup][0]
            cand[mv] = (cand[mv] + need) % p

    return True


def propagate_assignment(
    partial: Dict[str, int],
    polys: List[PolyFp],
    bool_vars: Set[str],
    bit_decomps: List[Tuple[str, List[str]]],
    p: int,
) -> Optional[Dict[str, int]]:
    """
    Exact algebraic constraint propagation over F_p.
    Returns updated assignment dict, or None on contradiction.
    """
    assign = {k: v % p for k, v in partial.items()}
    bit_map_by_target: Dict[str, List[List[str]]] = defaultdict(list)
    for tv, bvars in bit_decomps:
        bit_map_by_target[tv].append(bvars)

    for _ in range(len(polys) + 32):
        changed = False

        # 1. Bit-decomposition decoding: if target X is known and bits b_0..b_{k-1} are unknown
        for tv, bvars_list in bit_map_by_target.items():
            if tv in assign:
                val = assign[tv] % p
                for bvars in bvars_list:
                    if any(bv not in assign for bv in bvars):
                        k = len(bvars)
                        if 0 <= val < (1 << k):
                            for i, bv in enumerate(bvars):
                                bit = (val >> i) & 1
                                if bv in assign and assign[bv] != bit:
                                    return None
                                if bv not in assign:
                                    assign[bv] = bit
                                    changed = True

        # 2. Single-unassigned-variable exact solve (degree 1 and degree 2)
        for poly in polys:
            red = poly.partial_eval(assign)
            if red.is_zero():
                continue
            vs = red.variables()
            if not vs:
                # Nonzero constant == 0 -> contradiction!
                return None
            if len(vs) == 1:
                v = next(iter(vs))
                uni = red.as_univariate(v)
                if uni is None:
                    continue
                roots = upoly_roots_fp(uni, p)
                if not roots:
                    return None
                if len(roots) == 1:
                    assign[v] = roots[0]
                    changed = True

        if not changed:
            break

    return assign


class AlgebraicForgeryEngine:
    """
    Domain-agnostic, variable-name-invariant finite-field witness forgery engine.
    Implements Strategies 1 through 7 uniformly over F_p.
    """

    def __init__(self, c_lib: Optional[CSmallFieldLib] = None) -> None:
        self.c_lib = c_lib

    def forge(self, ir: CircuitIR) -> Optional[Dict[str, Any]]:
        p = ir.prime
        w1 = ir.honest_witness

        # Sanity: honest witness must satisfy 100% of constraints
        for idx, cm in enumerate(ir.constraints):
            if cm.poly.eval(w1) % p != 0:
                raise RuntimeError(f"Honest witness fails constraint {idx} in {ir.case_id}: {cm.raw_expr}")
        lu_ok, _ = verify_logup_exact(ir, w1, c_lib=None)
        if not lu_ok:
            raise RuntimeError(f"Honest witness fails LogUp in {ir.case_id}")

        polys = [cm.poly for cm in ir.constraints]
        bool_vars = detect_boolean_vars(ir)
        bit_decomps = detect_bit_decompositions(ir, bool_vars)

        def accept(cand: Dict[str, int], strategy: str, pub_flip: Optional[str] = None) -> Optional[Dict[str, Any]]:
            # Fill missing auxiliary vars with honest witness if needed
            full = dict(w1)
            full.update({k: v % p for k, v in cand.items()})
            if ir.logup and pub_flip is None:
                if not solve_logup_recv_mults(ir, full):
                    return None
            ok, reason, sz_stats = verify_witness_against_ir(
                ir, full, c_lib=self.c_lib, allow_unconstrained_pub_flip=pub_flip
            )
            if not ok:
                return None
            diff_vars = sorted(v for v in ir.variables if full[v] % p != w1[v] % p)
            diff_targets = sorted(v for v in ir.target_signals if full[v] % p != w1[v] % p)
            return {
                "strategy": strategy,
                "verify_status": reason,
                "logup_sz_trials_passed": sz_stats,
                "changed_vars": diff_vars,
                "changed_targets": diff_targets,
                "w2": {k: str(v % p) for k, v in full.items()},
            }

        # ---------------------------------------------------------------------
        # STRATEGY 1: Zero-Support Target / Unconstrained Public Input
        # ---------------------------------------------------------------------
        active_vars: Set[str] = set()
        for poly in polys:
            active_vars.update(poly.variables())
        for lu in ir.logup:
            for te in lu.tuple_exprs:
                active_vars.update(te.variables())
            active_vars.update(lu.mult_expr.variables())

        for tv in ir.target_signals:
            if tv not in active_vars and tv not in ir.fixed_inputs:
                cand = dict(w1)
                cand[tv] = (w1[tv] + 1) % p
                res = accept(cand, "S1_zero_support_target")
                if res:
                    return res

        # ---------------------------------------------------------------------
        # STRATEGY 2: Exact F_p Jacobian Nullspace + Line/Curve Intersection
        # ---------------------------------------------------------------------
        reduced_polys = [poly.partial_eval(ir.fixed_inputs) for poly in polys]
        reduced_polys = [rp for rp in reduced_polys if not rp.is_zero()]
        fixed_set = set(ir.fixed_inputs.keys())
        free_vars = [v for v in ir.variables if v not in fixed_set]
        target_set = set(ir.target_signals)

        if free_vars and len(free_vars) <= 300:
            jac: List[List[int]] = []
            for rp in reduced_polys:
                row = [rp.derivative_at(v, w1) for v in free_vars]
                if any(row):
                    jac.append(row)
            basis = nullspace_mod(jac, len(free_vars), p)

            # Test single basis vectors and small pairwise combinations
            directions: List[List[int]] = list(basis)
            if 1 < len(basis) <= 8:
                for i in range(len(basis)):
                    for j in range(i + 1, len(basis)):
                        directions.append([(basis[i][k] + basis[j][k]) % p for k in range(len(free_vars))])

            for vec in directions:
                if not any(vec[i] != 0 and free_vars[i] in target_set for i in range(len(free_vars))):
                    continue
                # Substitute w(t) = w1 + t * vec into each reduced polynomial
                t_polys: List[List[int]] = []
                all_identically_zero = True
                for rp in reduced_polys:
                    # Build univariate polynomial in t
                    up: List[int] = []
                    for mon, coeff in rp.terms.items():
                        term_u = [coeff]
                        for vn in mon:
                            vi = free_vars.index(vn)
                            term_u = upoly_mul(term_u, [w1[vn], vec[vi]], p)
                        up = upoly_add(up, term_u, p)
                    if up:
                        all_identically_zero = False
                        t_polys.append(up)

                if all_identically_zero:
                    for t_val in (1, 2, p - 1):
                        cand = dict(w1)
                        for i, vn in enumerate(free_vars):
                            cand[vn] = (w1[vn] + t_val * vec[i]) % p
                        res = accept(cand, "S2_jacobian_nullspace_flat")
                        if res:
                            return res
                else:
                    g = t_polys[0]
                    for tp in t_polys[1:]:
                        g = upoly_gcd(g, tp, p)
                        if len(g) <= 2:
                            break
                    # Divide out t (since t=0 is w1)
                    if len(g) >= 2 and g[0] == 0:
                        g_shift = g[1:]
                        for t_root in upoly_roots_fp(g_shift, p):
                            if t_root == 0:
                                continue
                            cand = dict(w1)
                            for i, vn in enumerate(free_vars):
                                cand[vn] = (w1[vn] + t_root * vec[i]) % p
                            res = accept(cand, "S2_jacobian_nullspace_secant")
                            if res:
                                return res

        # ---------------------------------------------------------------------
        # STRATEGY 3: Symbolic Linear Elimination + Cantor-Zassenhaus Roots
        # ---------------------------------------------------------------------
        res_s3 = self._strategy_symbolic_elimination(ir, reduced_polys, accept)
        if res_s3:
            return res_s3

        # ---------------------------------------------------------------------
        # STRATEGY 4: Modular Bit-Decomposition Aliasing Probe (2^k > p)
        # ---------------------------------------------------------------------
        for target_var, bvars in bit_decomps:
            k = len(bvars)
            if (1 << k) > p:
                val = w1[target_var] % p
                alias_val = val + p
                if alias_val < (1 << k):
                    partial = dict(ir.fixed_inputs)
                    partial[target_var] = val
                    for i, bv in enumerate(bvars):
                        partial[bv] = (alias_val >> i) & 1
                    prop = propagate_assignment(partial, polys, bool_vars, bit_decomps, p)
                    if prop is not None:
                        res = accept(prop, "S4_bit_decomposition_aliasing")
                        if res:
                            return res

        # ---------------------------------------------------------------------
        # STRATEGY 5: Algebraic Perturbation + Exact Constraint Propagation
        # ---------------------------------------------------------------------
        res_s5 = self._strategy_perturb_and_propagate(
            ir, polys, bool_vars, bit_decomps, free_vars, accept
        )
        if res_s5:
            return res_s5

        # ---------------------------------------------------------------------
        # STRATEGY 6: General LogUp Multi-Table Swap & Multiplicity Cancellation
        # ---------------------------------------------------------------------
        if ir.logup:
            res_s6 = self._strategy_logup_forgery(
                ir, polys, reduced_polys, bool_vars, bit_decomps, free_vars, accept
            )
            if res_s6:
                return res_s6

        # ---------------------------------------------------------------------
        # STRATEGY 7: Compiled C99 Small-Field Parallel Residual Search
        # ---------------------------------------------------------------------
        if self.c_lib is not None and p < (1 << 32):
            c_cand = self.c_lib.search_counterexample(ir, total_samples=120000, n_threads=MAX_C_THREADS)
            if c_cand is not None:
                res = accept(c_cand, "S7_c99_smallfield_parallel_search")
                if res:
                    return res

        # ---------------------------------------------------------------------
        # FALLBACK (R1CS / Public-Input Malleability): Unconstrained Public Input
        # Only triggers if an entire declared public input (not merely a padding
        # row of a constrained AIR column) has zero support in all constraints.
        # ---------------------------------------------------------------------
        for pub in ir.declared_public_inputs:
            if pub not in active_vars:
                if ir.fmt == "plonky3_air" and "_r" in pub:
                    col_prefix = pub.rsplit("_r", 1)[0] + "_r"
                    if any(v.startswith(col_prefix) for v in active_vars):
                        continue
                cand = dict(w1)
                cand[pub] = (w1[pub] + 1) % p
                res = accept(cand, "S1b_unconstrained_public_input", pub_flip=pub)
                if res:
                    return res

        return None

    def _strategy_symbolic_elimination(
        self,
        ir: CircuitIR,
        reduced_polys: List[PolyFp],
        accept: Any,
        ignore_logup: bool = False,
    ) -> Optional[Dict[str, Any]]:
        p = ir.prime
        w1 = ir.honest_witness
        eqs = list(reduced_polys)
        elim_stack: List[Tuple[str, PolyFp]] = []

        # Iteratively eliminate small degree-1 pivot variables
        for _ in range(64):
            piv_found = False
            for idx, poly in enumerate(eqs):
                if poly.is_zero() or len(poly.terms) > 12:
                    continue
                for v in sorted(poly.variables()):
                    lp = poly.linear_pivot(v)
                    if lp is None:
                        continue
                    c_var, rest = lp
                    if len(rest.terms) > 8:
                        continue
                    # Replace v -> (-c_var^{-1}) * rest
                    repl = rest.scale((-inv_mod(c_var, p)) % p)
                    # Check degree growth stays modest
                    new_eqs: List[PolyFp] = []
                    too_big = False
                    for j, eq in enumerate(eqs):
                        if j == idx:
                            continue
                        sub_eq = eq.substitute_var(v, repl)
                        if len(sub_eq.terms) > 128 or sub_eq.degree() > 6:
                            too_big = True
                            break
                        if not sub_eq.is_zero():
                            new_eqs.append(sub_eq)
                    if too_big:
                        continue
                    elim_stack.append((v, repl))
                    eqs = new_eqs
                    piv_found = True
                    break
                if piv_found:
                    break
            if not piv_found:
                break

        # Search univariate polynomials of degree >= 2 in remaining equations
        for eq in eqs:
            vs = eq.variables()
            if len(vs) != 1:
                continue
            u = next(iter(vs))
            uni = eq.as_univariate(u)
            if not uni or len(uni) <= 2:
                continue
            roots = upoly_roots_fp(uni, p)
            for r in roots:
                if r == w1[u] % p:
                    continue
                cand = dict(w1)
                cand[u] = r
                # Back-substitute eliminated variables in reverse order
                for ev, repl in reversed(elim_stack):
                    cand[ev] = repl.eval(cand) % p
                if ignore_logup:
                    # Used internally by Strategy 6b to discover Main-AIR alternate roots
                    if all(cm.poly.eval(cand) % p == 0 for cm in ir.constraints):
                        return {"w2_raw": cand}
                else:
                    res = accept(cand, "S3_symbolic_elim_cantor_zassenhaus")
                    if res:
                        return res
        return None

    def _strategy_perturb_and_propagate(
        self,
        ir: CircuitIR,
        polys: List[PolyFp],
        bool_vars: Set[str],
        bit_decomps: List[Tuple[str, List[str]]],
        free_vars: List[str],
        accept: Any,
    ) -> Optional[Dict[str, Any]]:
        p = ir.prime
        w1 = ir.honest_witness

        # Prioritize non-boolean variables first, then boolean variables (excluding 254-bit bit arrays)
        bit_array_vars: Set[str] = set()
        for _, bvars in bit_decomps:
            if len(bvars) > 16:
                bit_array_vars.update(bvars)

        candidates = [v for v in free_vars if v not in bit_array_vars]
        # Sort so target & non-boolean vars are probed first
        target_set = set(ir.target_signals)
        candidates.sort(key=lambda v: (v in bool_vars, v not in target_set, v))

        for var in candidates:
            v1 = w1[var] % p
            if var in bool_vars:
                probes = [1 - v1] if v1 in (0, 1) else [0, 1]
            else:
                probes = [
                    (v1 - 1) % p,
                    (v1 + 1) % p,
                    2 % p,
                    0,
                    1,
                    (p - 1) % p,
                    (p - 10) % p,
                    (p - 5) % p,
                    (p - v1) % p,
                    50 % p,
                ]
            seen_p: Set[int] = {v1}
            for pv in probes:
                pv %= p
                if pv in seen_p:
                    continue
                seen_p.add(pv)

                # Start ONLY from fixed_inputs + {var: pv} so dependent vars recompute freely!
                partial = dict(ir.fixed_inputs)
                partial[var] = pv
                prop = propagate_assignment(partial, polys, bool_vars, bit_decomps, p)
                if prop is None:
                    continue

                # If some free variables remain unassigned, iteratively anchor remaining
                # non-dependent variables to w1 and re-propagate.
                rem = [v for v in free_vars if v not in prop]
                if rem:
                    # Anchor non-bit/non-derived vars from w1 one by one and propagate
                    for rv in rem:
                        if rv in prop:
                            continue
                        trial = dict(prop)
                        trial[rv] = w1[rv] % p
                        prop2 = propagate_assignment(trial, polys, bool_vars, bit_decomps, p)
                        if prop2 is not None:
                            prop = prop2

                res = accept(prop, "S5_perturb_and_propagate")
                if res:
                    return res
        return None

    def _strategy_logup_forgery(
        self,
        ir: CircuitIR,
        polys: List[PolyFp],
        reduced_polys: List[PolyFp],
        bool_vars: Set[str],
        bit_decomps: List[Tuple[str, List[str]]],
        free_vars: List[str],
        accept: Any,
    ) -> Optional[Dict[str, Any]]:
        p = ir.prime
        w1 = ir.honest_witness
        by_bus: Dict[str, Tuple[List[LogUpInteraction], List[LogUpInteraction]]] = defaultdict(lambda: ([], []))
        for lu in ir.logup:
            if lu.direction == "send":
                by_bus[lu.bus][0].append(lu)
            else:
                by_bus[lu.bus][1].append(lu)

        # --- Strategy 6a: Cross-Table Row Swap ---
        for bus, (sends, recvs) in by_bus.items():
            table_tuples = []
            seen_t = set()
            for r in recvs:
                tup = tuple(e.eval(w1) % p for e in r.tuple_exprs)
                if tup not in seen_t:
                    seen_t.add(tup)
                    table_tuples.append(tup)

            for s in sends:
                honest_m = s.mult_expr.eval(w1) % p
                if honest_m == 0:
                    continue
                honest_tup = tuple(e.eval(w1) % p for e in s.tuple_exprs)
                for alt_tup in table_tuples:
                    if alt_tup == honest_tup:
                        continue
                    # Enforce send tuple expressions == alt_tup as extra constraints
                    extra_polys = [
                        s.tuple_exprs[i] - PolyFp.const(p, alt_tup[i])
                        for i in range(len(alt_tup))
                    ]
                    partial = dict(ir.fixed_inputs)
                    prop = propagate_assignment(partial, polys + extra_polys, bool_vars, bit_decomps, p)
                    if prop is None:
                        continue
                    # Anchor remaining free non-recv-mult vars to w1
                    for rv in free_vars:
                        if rv not in prop:
                            trial = dict(prop)
                            trial[rv] = w1[rv] % p
                            prop2 = propagate_assignment(trial, polys + extra_polys, bool_vars, bit_decomps, p)
                            if prop2 is not None:
                                prop = prop2
                    res = accept(prop, "S6a_logup_cross_table_swap")
                    if res:
                        return res

        # --- Strategy 6b: LogUp Multiplicity Cancellation (m_a + m_b == 0 mod p) ---
        # Find alternate Main-AIR witness ignoring LogUp, then try cancelling send poles mod p
        alt_roots: List[Dict[str, int]] = []
        r3 = self._strategy_symbolic_elimination(ir, reduced_polys, accept, ignore_logup=True)
        if r3 and "w2_raw" in r3:
            alt_roots.append(r3["w2_raw"])

        # Also check univariate nonlinear equations directly across all rows
        for poly in reduced_polys:
            vs = poly.variables()
            if len(vs) == 1:
                u = next(iter(vs))
                uni = poly.as_univariate(u)
                if uni and len(uni) > 2:
                    for root in upoly_roots_fp(uni, p):
                        if root != w1[u] % p:
                            partial = dict(ir.fixed_inputs)
                            partial[u] = root
                            prop = propagate_assignment(partial, polys, bool_vars, bit_decomps, p)
                            if prop is not None:
                                alt_roots.append(prop)

        for alt_base in alt_roots:
            for bus, (sends, recvs) in by_bus.items():
                # Group active sends with identical tuple values in alt_base
                by_tup: Dict[Tuple[int, ...], List[LogUpInteraction]] = defaultdict(list)
                for s in sends:
                    # Evaluate tuple using alt_base falling back to w1
                    env = dict(w1)
                    env.update(alt_base)
                    tup = tuple(e.eval(env) % p for e in s.tuple_exprs)
                    mvars = list(s.mult_expr.variables())
                    if len(mvars) == 1 and mvars[0] not in ir.fixed_inputs:
                        by_tup[tup].append(s)

                for tup, group in by_tup.items():
                    if len(group) < 2:
                        continue
                    # Try cancelling multiplicities: m_0 = 1, ..., m_{k-2} = 1, m_{k-1} = -(k-1) mod p
                    k = len(group)
                    partial = dict(ir.fixed_inputs)
                    for tv_k, tv_v in alt_base.items():
                        partial[tv_k] = tv_v
                    for idx_g, s_item in enumerate(group):
                        mvar = next(iter(s_item.mult_expr.variables()))
                        partial[mvar] = 1 if idx_g < k - 1 else (p - (k - 1)) % p
                    prop = propagate_assignment(partial, polys, bool_vars, bit_decomps, p)
                    if prop is None:
                        continue
                    res = accept(prop, "S6b_logup_multiplicity_cancellation")
                    if res:
                        return res

        return None


# =============================================================================
# 8. Blind Runner CLI
# =============================================================================

def audit_case(
    ir: CircuitIR,
    c_lib: Optional[CSmallFieldLib] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    static_warnings = run_static_analyzer(ir)
    engine = AlgebraicForgeryEngine(c_lib=c_lib)
    forgery = engine.forge(ir)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if forgery is not None:
        verdict = "CONFIRMED_VULNERABLE"
    elif static_warnings:
        verdict = "STATIC_WARNING_ONLY"
    else:
        verdict = "CLEAN"

    return {
        "case_id": ir.case_id,
        "format": ir.fmt,
        "field": ir.field,
        "prime": str(ir.prime),
        "n_variables": len(ir.variables),
        "n_constraints": len(ir.constraints),
        "n_logup_interactions": len(ir.logup),
        "verdict": verdict,
        "static_flagged": len(static_warnings) > 0,
        "static_warnings": static_warnings,
        "forgery_confirmed": forgery is not None,
        "forgery": forgery,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def run_blind_suite(blind_dir: Path) -> Dict[str, Any]:
    index = json.loads((blind_dir / "blind_index.json").read_text(encoding="utf-8"))
    c_lib = CSmallFieldLib(LIB_PATH)
    results: List[Dict[str, Any]] = []
    for case_id in index["cases"]:
        ir = load_blind_case(blind_dir, case_id)
        results.append(audit_case(ir, c_lib=c_lib))
    return {
        "auditor_version": "zk_auditor_n10_v1",
        "c_accelerator_loaded": c_lib.lib is not None,
        "c_max_threads": MAX_C_THREADS,
        "total_audited": len(results),
        "confirmed_forgeries": sum(1 for r in results if r["forgery_confirmed"]),
        "static_flagged": sum(1 for r in results if r["static_flagged"]),
        "results": results,
    }


def main() -> None:
    blind_dir = BASE_DIR / "corpus_zk_bugs" / "blind"
    out = run_blind_suite(blind_dir)
    out_path = BASE_DIR / "audit_blind_output.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(
        f"Blind audit complete: {out['total_audited']} cases | "
        f"confirmed_forgeries={out['confirmed_forgeries']} | "
        f"static_flagged={out['static_flagged']} | "
        f"c_accel={out['c_accelerator_loaded']}"
    )


if __name__ == "__main__":
    main()
