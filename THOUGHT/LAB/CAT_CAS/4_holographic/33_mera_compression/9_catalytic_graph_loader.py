"""MERA compatibility entry point for the EIGEN_HOLO catalytic graph loader."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.9_catalytic_graph_loader")
finally:
    sys.path.remove(_lab)

ModuleNode = _impl.ModuleNode
CatalyticGraph = _impl.CatalyticGraph
CatalyticSession = _impl.CatalyticSession
build_manifest = _impl.build_manifest
manifest_files = _impl.manifest_files
load_graph = _impl.load_graph
_graph_from_files = _impl._graph_from_files
graph_from_tensors = _impl.graph_from_tensors
main = _impl.main


if __name__ == "__main__":
    main()
