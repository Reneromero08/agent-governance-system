"""Compatibility package: legacy ``lib.*`` imports over ``_lib.alignment``.

Older code in this tree imports the alignment helpers as a top-level ``lib``
package::

    from lib.mds import classical_mds
    import lib.handshake

The canonical implementations live in ``_lib.alignment``. This package
re-exports those exact module objects and registers them under
``sys.modules["lib.<name>"]`` so both spellings resolve to one implementation
(no code duplication, no divergent copies).
"""

import importlib
import importlib.util
import sys
from pathlib import Path

_EIGEN_ROOT = Path(__file__).resolve().parent.parent
_ALIGN_DIR = _EIGEN_ROOT / "_lib" / "alignment"


def _load_alignment_pkg():
    pkg_name = "eigen_buddy_alignment"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        str(_ALIGN_DIR / "__init__.py"),
        submodule_search_locations=[str(_ALIGN_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load alignment package from {_ALIGN_DIR}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


_align = _load_alignment_pkg()
mds = _align.mds
procrustes = _align.procrustes
protocol = _align.protocol
handshake = _align.handshake
eigen_compress = _align.eigen_compress

# The adapters subpackage is loaded through the alignment package so its
# intra-package relative imports (``from ..protocol import ...``) resolve.
adapters = importlib.import_module(f"{_align.__name__}.adapters")

_SUBMODULES = {
    "mds": mds,
    "procrustes": procrustes,
    "protocol": protocol,
    "handshake": handshake,
    "eigen_compress": eigen_compress,
    "adapters": adapters,
}

for _name, _module in _SUBMODULES.items():
    sys.modules[f"{__name__}.{_name}"] = _module

__all__ = list(_SUBMODULES)
