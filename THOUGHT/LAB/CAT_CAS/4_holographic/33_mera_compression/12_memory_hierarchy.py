"""MERA entry point for the shared EIGEN_HOLO 12_memory_hierarchy module."""
from importlib import import_module
from pathlib import Path
import sys


_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.12_memory_hierarchy")
finally:
    sys.path.remove(_lab)

TierConfig = _impl.TierConfig
SSD_TIER = _impl.SSD_TIER
HDD_TIER = _impl.HDD_TIER
RAM_TIER = _impl.RAM_TIER
CPU_TIER = _impl.CPU_TIER
GPU_TIER = _impl.GPU_TIER
CASSETTE_PLACEMENT = _impl.CASSETTE_PLACEMENT
TapeFragment = _impl.TapeFragment
CatalyticTape = _impl.CatalyticTape
MemoryAwareLoader = _impl.MemoryAwareLoader
SaturatedForward = _impl.SaturatedForward
main = _impl.main


if __name__ == "__main__":
    main()
