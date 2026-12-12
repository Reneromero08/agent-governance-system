"""MERA entry point for the shared EIGEN_HOLO wormhole implementation."""
from importlib import import_module
from pathlib import Path
import sys

_lab = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, _lab)
try:
    _impl = import_module("EIGEN_HOLO.holo.weights.pipeline.02_wormhole.18_swarm_tape_comm")
finally:
    sys.path.remove(_lab)

SlotType = _impl.SlotType
TapeSlot = _impl.TapeSlot
SwarmTape = _impl.SwarmTape
SwarmAgent = _impl.SwarmAgent
demo_swarm_communication = _impl.demo_swarm_communication

if __name__ == "__main__":
    demo_swarm_communication()
