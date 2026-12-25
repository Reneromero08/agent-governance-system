"""EIGEN_HOLO.eigen_buddy.core - Unified v5 runtime & lazy legacy v1-v4 exports.

Zero-PyTorch v5 modules (`EigenBuddyHoloAdapterBankV5`, `EigenBuddyRuntimeV5`) are exported
eagerly so pure-NumPy `.holo` v5 callers incur zero `torch` startup cost. Legacy PyTorch
v1/v2/v3/v4 symbols remain 100% importable via PEP-562 lazy `__getattr__`.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

from .holo_adapter_bank_v5 import EigenBuddyHoloAdapterBankV5
from .runtime_v5 import EigenBuddyRuntimeV5

_LAZY_TORCH_EXPORTS: Dict[str, Tuple[str, str]] = {
    "MultiHeadComplexAttention": (".attention", "MultiHeadComplexAttention"),
    "MultiHeadComplexAttentionV2": (".attention_v2", "MultiHeadComplexAttentionV2"),
    "CatalyticCoreV2": (".catalytic_core_v2", "CatalyticCoreV2"),
    "CatalyticFeistelV2": (".catalytic_core_v2", "CatalyticFeistelV2"),
    "SiCoupledCurvatureV2": (".catalytic_core_v2", "SiCoupledCurvatureV2"),
    "CurvatureModulator": (".curvature", "CurvatureModulator"),
    "ComplexBilinearCouplingNetV3": (".eigen_buddy_v3", "ComplexBilinearCouplingNetV3"),
    "CyberneticDfThermostatV3": (".eigen_buddy_v3", "CyberneticDfThermostatV3"),
    "DirectFeedbackTrainerV3": (".eigen_buddy_v3", "DirectFeedbackTrainerV3"),
    "EigenBuddyV3": (".eigen_buddy_v3", "EigenBuddyV3"),
    "FusedComplexHermitianAttnV3": (".eigen_buddy_v3", "FusedComplexHermitianAttnV3"),
    "ReversibleComplexLayerV3": (".eigen_buddy_v3", "ReversibleComplexLayerV3"),
    "UnitaryCayleyMixerV3": (".eigen_buddy_v3", "UnitaryCayleyMixerV3"),
    "ContinuousShearSL4BlockV4": (".eigen_buddy_v4", "ContinuousShearSL4BlockV4"),
    "EigenBuddyV4": (".eigen_buddy_v4", "EigenBuddyV4"),
    "PhaseQueryAttentionReadoutV4": (".eigen_buddy_v4", "PhaseQueryAttentionReadoutV4"),
    "ReversibleSetPairScorerV4": (".eigen_buddy_v4", "ReversibleSetPairScorerV4"),
    "SpeculativeTapeSession": (".eigen_buddy_v4", "SpeculativeTapeSession"),
    "reversible_rollout_sl4": (".eigen_buddy_v4", "reversible_rollout_sl4"),
    "select_safe_device": (".eigen_buddy_v4", "select_safe_device"),
    "NativeEigenCore": (".engine", "NativeEigenCore"),
    "NativeEigenCoreV2": (".engine_v2", "NativeEigenCoreV2"),
    "CatalyticForwardAdapterV2": (".forward_adapter_v2", "CatalyticForwardAdapterV2"),
    "NonAbelianGroupFeistelV3": (".nonabelian_v3", "NonAbelianGroupFeistelV3"),
    "ste_quantize_q16": (".nonabelian_v3", "ste_quantize_q16"),
    "PhaseAccumulator": (".phase", "PhaseAccumulator"),
    "ComplexPositionEncoding": (".position", "ComplexPositionEncoding"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_TORCH_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_rel, attr = spec
    mod = importlib.import_module(mod_rel, package=__name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


__all__ = [
    "EigenBuddyHoloAdapterBankV5",
    "EigenBuddyRuntimeV5",
    *_LAZY_TORCH_EXPORTS.keys(),
]
