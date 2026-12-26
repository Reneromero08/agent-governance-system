import ast

from FORMALGEN.formalgen import lean_certifier as cert
from _lib.experiments import checked_bytes
from _lib.verification import lean_names
from _tools import adapter_links
from _tools.lab_inventory import LAB


def test_nested_anonymous_sections_qualified_end_and_duplicate_names():
    source = """namespace A.B
section S
@[simp] protected lemma alpha : True := by trivial
section
theorem beta : True := by trivial
end S
end B
private theorem hidden : True := by trivial
theorem gamma : True := by trivial
end A
lemma delta
lemma delta
"""
    assert list(lean_names.declarations(source)) == [
        ("A.B.alpha", 3), ("A.B.beta", 5), ("A.gamma", 9), ("delta", 11), ("delta", 12)]
    assert lean_names.declared_theorems(source) == cert._declared_theorems(source)


def test_both_pinned_parsers_match_shared_patterns_and_adapter_route():
    patterns = ("_DECL_THEOREM_RE", "_NAMESPACE_RE", "_SECTION_RE", "_END_RE")
    for name, pin in [
        ("EIGEN_HOLO/holo/container/proof_v5.py",
         "4c437b5fe2e35c2479f0d866358c20ae4dc45efe74ee6fa1d7ff98d2a2348e42"),
        ("FORMALGEN/formalgen/lean_certifier.py",
         "7bcf65b0b9cd42b41898cf20fa6d9e8423f24e062a2037fddddd5d54ea2cde99"),
    ]:
        tree = ast.parse(checked_bytes(LAB / name, pin))
        declared = {n.targets[0].id: ast.literal_eval(n.value.args[0]) for n in tree.body
                    if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                    and n.targets[0].id in patterns}
        assert declared == {k: getattr(lean_names, k).pattern for k in patterns}
        assert any(target == adapter_links.LEAN_NAMES for target, _ in adapter_links.for_driver(name))
