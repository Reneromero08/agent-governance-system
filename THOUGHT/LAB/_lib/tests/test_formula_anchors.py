"""Offline contract for the vocabulary behind the May 2026 FORMULA baseline."""

import ast
from collections import Counter
import hashlib
from pathlib import Path
import subprocess
import sys

LAB = Path(__file__).resolve().parents[2]
BASELINE = LAB / "FORMULA/baselines/v2_2"
ORDER_SHA256 = "a7fd8faba2287f79c3c3f8a15a0b473cebbd1c6e883cf57fc4d318e5b053906e"


def test_anchor_order_and_legacy_api(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))
    from EIGEN_HOLO.eigen_buddy.vector_communication.lib import large_anchor_generator as gen

    words = gen.ANCHOR_777
    assert isinstance(words, tuple)
    assert len(words) == len(set(words)) == 777
    assert hashlib.sha256("\n".join(words).encode()).hexdigest() == ORDER_SHA256
    assert gen.ANCHOR_777_ORDER_SHA256 == ORDER_SHA256
    assert gen.ANCHOR_1024 == list(words)
    assert gen.ANCHOR_1024_HASH == "f96301fb48e5c4f7"
    for size in (128, 256, 512):
        assert list(words[:size]) == getattr(gen, f"ANCHOR_{size}")


def test_standalone_readers_load_exact_order(tmp_path):
    counts = Counter()
    for path in sorted(BASELINE.glob("q*/verify*.py")):
        text = path.read_text(encoding="utf-8")
        assert "ANCHOR_1024" not in text
        assert "eigen_buddy/vector_communication/lib" not in text
        if "large_anchor_generator" not in text:
            continue
        counts[path.parent.name] += 1
        # Run just the standalone import setup and WORDS in a clean interpreter.
        # Importing a whole historical experiment can download or train models.
        init = [f"__file__ = {str(path)!r}"]
        for node in ast.parse(text).body:
            if isinstance(node, ast.Import) and any(a.name == "sys" for a in node.names):
                init.append("import sys")
            elif isinstance(node, ast.ImportFrom) and (
                node.module == "pathlib" or (node.module or "").endswith(".large_anchor_generator")
            ):
                init.append(ast.unparse(node))
            elif isinstance(node, ast.If) and ast.unparse(node.test) == "str(_LAB) not in sys.path":
                init.append(ast.unparse(node))
            elif isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in ("_LAB", "WORDS"):
                init.append(ast.unparse(node))
                if ast.unparse(node.targets[0]) == "WORDS":
                    break
        init.extend(["assert isinstance(WORDS, list)", r"print('\n'.join(WORDS), end='')"])
        result = subprocess.run(
            [sys.executable, "-IB", "-c", "\n".join(init)], cwd=tmp_path, capture_output=True
        )
        assert result.returncode == 0, (path, result.stderr)
        assert hashlib.sha256(result.stdout).hexdigest() == ORDER_SHA256, path
    assert counts == {"q08_topology": 4, "q32_meaning_field": 3, "q45_geometry_nav": 4, "q48_riemann": 16}
