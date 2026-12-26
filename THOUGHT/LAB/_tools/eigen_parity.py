"""Check sealed Eigen Buddy kernels on synthetic inputs without importing a candidate."""
import ast
import math

from _lib import eigen_inference as shared
from _lib.env_paths import lab_root
from _lib.experiments import inputs
from _lib.verification import require_checks

PINS = {
    "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave36c2_cwall1_gen5_supervertex.py":
        "46187aa69c116afd0223d05e4634fce6aa77dfee0973ffa8b5a7fc95dd093e51",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen3_distilled.py":
        "c74693f0d056c0ae068b0535d0a04e977adea07fc8ebe0d116e980ef09581400",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen4_distilled.py":
        "cf0b27f7bd2fd5c25adad88b4cb1e0611f242bd7079e4995c5bb3247ba3b3c21",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen5_distilled.py":
        "2129e3ce69813f5eeddb33c4e4204c9b1295dd93cb4260e7aeed897a3502af92",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen6_distilled.py":
        "a03c6cef78d79ab21f11106dd1ae2c36fd027de75a5fb59a0677774e0e210ae8",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen7_distilled.py":
        "59d9f48e4c5aa87f13ada01ba8ab2d4001131dce18a25fea6ea9aa694cf979c8",
    "CAT_CAS/active/c_wall_1_stconn/moonshot_core/candidates/cand_stconn_gen6_adaptive_horizon.py":
        "605a7f18ad9b411effd2a5dd65a6c891bbcf62ba4f1501526bd0b5a1754139c6",
}
FEATURES = frozenset(p for p in PINS if p.endswith((
    "gen5_distilled.py", "gen6_distilled.py", "gen7_distilled.py", "gen6_adaptive_horizon.py")))
PARAMS = ("_W1", "_B1", "_W2", "_B2")
WALK = ("_MASK32", "_LCG_A", "_LCG_C", "_LCG_INV_A", "_LCG_INV_C")


def kernels(data, include_walk):
    """Called only on byte-pinned files. No solver, CLI, decorator or import is selected."""
    wanted = {"_distilled_score_v3"}
    params = set(PARAMS)
    if include_walk:
        wanted.update({"_CatalyticLCG", "_multiscale_flux_gview", "_local_features_v3"})
        params.update(WALK)
    scope = {"math": math}
    body = []
    for node in ast.parse(data).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            if isinstance(target, ast.Name) and target.id in params:
                value = ast.literal_eval(node.value)
                if repr(value) != repr(getattr(shared, target.id)):
                    raise ValueError(f"Coefficient drift in {target.id}")
                scope[target.id] = value
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in wanted:
            body.append(node)
    if not params <= scope.keys() or {item.name for item in body} != wanted or len(body) != len(wanted):
        raise ValueError("Incomplete kernel set")
    import __future__
    exec(compile(ast.Module(body=body, type_ignores=[]), "<reviewed kernel>", "exec",
                 flags=__future__.annotations.compiler_flag), scope)
    return scope


class Probe:
    """Cycle, asymmetric branch, source, sink and isolated vertex."""
    out = ((1, 2), (0,), (1, 3), (), (0,), ())
    incoming = ((1, 4), (0, 2), (0,), (2,), (), ())

    def out_degree(self, u):
        return len(self.out[u])

    def in_degree(self, u):
        return len(self.incoming[u])

    def out_neighbor(self, u, i):
        return self.out[u][i]

    def in_neighbor(self, u, i):
        return self.incoming[u][i]


def features(scope, graph, u, walks):
    original = bytearray(b"test")
    one = scope["_CatalyticLCG"](original.copy())
    two = shared.CatalyticLCG(original.copy())
    expected = scope["_local_features_v3"](graph, u, one, n_walks=walks)
    actual = shared.local_features_v3(graph, u, two, flux=scope["_multiscale_flux_gview"], n_walks=walks)
    if [x.hex() for x in actual] != [x.hex() for x in expected]:
        raise ValueError("Changed features")
    for rng in (one, two):
        rng.flush_to_tape()
        if rng.tape != original or rng.total_draws != rng.total_reversals:
            raise ValueError("Register did not return to its initial state")
    if one.total_draws != two.total_draws:
        raise ValueError("Changed draw count")
    return actual


def check():
    require_checks()
    data = inputs(lab_root(), PINS)
    cases = [[0.0] * 14, [(j - 7) / 8 for j in range(14)]]
    cases.extend([float(j == i) for j in range(14)] for i in range(14))
    graph = Probe()
    scores = vectors = 0
    for name, source in data.items():
        scope = kernels(source, name in FEATURES)
        extra = []
        if name in FEATURES:
            extra = [features(scope, graph, u, walks)
                     for u in range(len(graph.out)) for walks in (1, 3)]
            vectors += len(extra)
        for row in cases + extra:
            if shared.distilled_score_v3(row).hex() != scope["_distilled_score_v3"](row).hex():
                raise ValueError(f"Changed score in {name}")
            scores += 1
    if inputs(lab_root(), PINS) != data:
        raise ValueError("Changed candidates")
    return dict(scorers=len(PINS), extractors=len(FEATURES), vectors=vectors, scores=scores)


if __name__ == "__main__":
    print(check())
