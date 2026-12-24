"""Unified .holo v5 (HFS5) container package.

Exports the HFS5 binary container (`HoloDriveV5`), cryptographic spec constants,
and universal cross-format `.holo` inspection/migration utilities.
"""
from .spec_v5 import (
    ALIGN_4K,
    ALIGN_64,
    BLOCK_CODEC_RAW,
    BLOCK_CODEC_ZLIB,
    HFS5_ERR_ARG,
    HFS5_ERR_IO,
    HFS5_MAGIC,
    HFS5_OK,
    HFS5_STALE_EPOCH_BLOCKED,
    HFS5_TAMPER_DETECTED,
    HFS5_TENANT_CAP_DENIED,
    HFS5_VERSION,
)
from .holo_v5 import (
    HoloDriveV5,
    HoloEdgeV5,
    HoloPageV5,
    HoloTensorDescV5,
    HoloIntegrityError,
    HoloCapabilityError,
)
from .universal import (
    detect_holo_format,
    import_hfs4_into_v5,
    import_v14_into_v5,
    inspect_holo,
    scan_holo_directory,
    verify_holo,
)

__all__ = [
    "ALIGN_4K",
    "ALIGN_64",
    "BLOCK_CODEC_RAW",
    "BLOCK_CODEC_ZLIB",
    "HFS5_ERR_ARG",
    "HFS5_ERR_IO",
    "HFS5_MAGIC",
    "HFS5_OK",
    "HFS5_STALE_EPOCH_BLOCKED",
    "HFS5_TAMPER_DETECTED",
    "HFS5_TENANT_CAP_DENIED",
    "HFS5_VERSION",
    "HoloCapabilityError",
    "HoloDriveV5",
    "HoloEdgeV5",
    "HoloIntegrityError",
    "HoloPageV5",
    "HoloTensorDescV5",
    "detect_holo_format",
    "import_hfs4_into_v5",
    "import_v14_into_v5",
    "inspect_holo",
    "scan_holo_directory",
    "verify_holo",
]
