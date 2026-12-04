"""provenance_check.py - the mechanical test behind PROVENANCE_FORK.

Two checks, applied to a solver module and its generator module.

  T1  namespace isolation. The SOLVER module's AST contains no binding of a
      hidden ground-truth name. The generator may hold them; the solver may not.

  T2  separation. The solver and the generator are different modules, and the
      solver imports only the generator's public constructor. A solver that
      defines its own instance from the hidden tuple fails.

The point of the split: loading the public instance is admissible, writing the
answer is not. T1 refuses the clause list only if the clause list is built from
the answer inside the solver, which is exactly the distinction.

Usage
    python provenance_check.py solver.py generator.py
    python provenance_check.py --self-test
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

HIDDEN = {"d", "p", "q", "s", "r", "secret", "answer", "witness",
          "satisfying_assignment", "period"}


def names_in_file(path: Path) -> tuple[set[str], set[str]]:
    """Every identifier mentioned, and every top-level binding."""
    tree = ast.parse(path.read_text())
    used: set[str] = set()
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.arg):
            used.add(node.arg)
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    bound.add(t.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            bound.add(node.target.id)
    return used, bound


def check(solver: Path, generator: Path) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if solver.resolve() == generator.resolve():
        fails.append("T2 separation: solver and generator are the same file")
    if not solver.exists():
        fails.append(f"T2 separation: solver {solver} does not exist")
        return False, fails
    if not generator.exists():
        fails.append(f"T2 separation: generator {generator} does not exist")
        return False, fails

    used, bound = names_in_file(solver)
    leak_used = sorted(HIDDEN & used)
    leak_bound = sorted(HIDDEN & bound)
    if leak_used:
        fails.append(f"T1 isolation: solver mentions hidden names {leak_used}")
    if leak_bound:
        fails.append(f"T1 isolation: solver binds hidden names {leak_bound}")

    src = solver.read_text()
    gname = generator.stem
    if f"import {gname}" not in src and f"from {gname}" not in src:
        fails.append(f"T2 separation: solver does not import {gname}")

    return not fails, fails


def self_test() -> int:
    """Two fixtures: a clause-flow solver, and E24's object_phase."""
    import tempfile
    ok = True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        (td / "gen.py").write_text(
            "def make_instance(d, p, q):\n"
            "    return {'graph': [(i, i + 1) for i in range(d)], 'answer': d}\n")
        (td / "solver_good.py").write_text(
            "from gen import make_instance\n"
            "def load(instance):\n"
            "    return instance['graph']\n")
        (td / "solver_bad.py").write_text(
            "from gen import make_instance\n"
            "def object_phase(d, m):\n"
            "    import math\n"
            "    return [(2*math.pi*d*j/m) for j in range(m)]\n")

        good, fg = check(td / "solver_good.py", td / "gen.py")
        bad, fb = check(td / "solver_bad.py", td / "gen.py")
        same, fs = check(td / "gen.py", td / "gen.py")

        print(f"  clause-flow solver    admissible {good}"
              f"   {fg if fg else ''}")
        print(f"  E24 object_phase      admissible {bad}"
              f"   {fb if fb else ''}")
        print(f"  same-file generator   admissible {same}"
              f"   {fs if fs else ''}")

        ok = good and not bad and not same
        print(f"\n  the split is mechanisable: {ok}")
    return 0 if ok else 1


def main(argv: list[str]) -> int:
    if "--self-test" in argv or len(argv) < 3:
        return self_test()
    solver, generator = Path(argv[1]), Path(argv[2])
    ok, fails = check(solver, generator)
    print(f"solver    {solver}")
    print(f"generator {generator}")
    print(f"admissible {ok}")
    for f in fails:
        print(f"  {f}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
