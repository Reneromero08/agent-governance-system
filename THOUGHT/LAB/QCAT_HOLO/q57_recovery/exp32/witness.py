"""Analytic counterexample to treating a fixed hidden marginal as optimal."""
import ast
from fractions import Fraction
import warnings

import numpy as np
from scipy.linalg import LinAlgWarning, sqrtm

from .trial import ROOT, digest, require


def functions(relative, sha, names):
    """Use only reviewed numerical definitions. Neither peer suite is launched."""
    path = ROOT / "QCAT_HOLO" / relative
    source = path.read_bytes()
    require(digest(source) == sha, "peer code changed; check the historical revision")
    tree = ast.parse(source)
    selected = [node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name in names]
    require({node.name for node in selected} == set(names), "missing peer function")
    namespace = dict(np=np, sqrtm=sqrtm)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def witness():
    wave5 = functions("wave5/qcat_v5_hyperbolic_holo_stack_suite.py",
                      "56dd1461f83f01829baa9afa6336002efe9f12827827a4bc15f6de48d951f577",
                      ["uhlmann_fidelity"])
    wave8 = functions("wave8_meaning_waves/qcat_v8_meaning_waves_suite.py",
                      "65593ef316d57a4c05f09fa242822509388e9ea039680d94b7d9c5a3d89f1d20",
                      ["rdm", "vn_bits", "mutual_info_RF_bits",
                       "uhlmann_recovery_fidelity_from_complementary_erasure"])
    # Reference, hidden and survivor. Two-qubit registers with flag |10>.
    # On half the branches the receiver gets the flag instead of the diary.
    psi = np.zeros((2, 4, 4), complex)
    for a in (0, 1):
        psi[a, 2, a] = psi[a, a, 2] = .5
    re = psi.reshape(8, 4) @ psi.reshape(8, 4).conj().T
    hidden = np.trace(re.reshape(2, 4, 2, 4), axis1=0, axis2=2)
    with warnings.catch_warnings(record=True) as observed:
        warnings.filterwarnings("always", message="Matrix is singular.*", category=LinAlgWarning)
        f5 = wave5["uhlmann_fidelity"](re, np.kron(np.eye(2)/2, hidden))
    f8 = wave8["uhlmann_recovery_fidelity_from_complementary_erasure"](
        psi.reshape((2,)*5), [0, 1])["uhlmann_max_recovery_fidelity"]
    # Bob keeps the data subspace and emits I/2 on either nondata flag.
    survivor = psi.transpose(0, 2, 1).reshape(8, 4)
    rs = (survivor @ survivor.conj().T).reshape(2, 4, 2, 4)
    flag = np.trace(rs[:, 2:, :, 2:], axis1=1, axis2=3)
    ans = rs[:, :2, :, :2].reshape(4, 4) + np.kron(flag, np.eye(2)/2)
    v = np.eye(2).ravel()
    achieved = (v @ ans @ v).real/2
    p = Fraction(1, 2)
    fixed, optimum = (p + (1-p)/2)**2, p + (1-p)/4
    require(max(abs(f-float(fixed)) for f in (f5, f8)) < 1e-7, "fixed score changed")
    require(achieved == float(optimum) and fixed < optimum, "counterexample")
    return dict(wave5=float(f5), warnings=[str(w.message) for w in observed],
                wave8=float(f8), fixed=str(fixed),
                achieved=str(optimum), gap=str(optimum-fixed))


if __name__ == "__main__":
    print(witness())
