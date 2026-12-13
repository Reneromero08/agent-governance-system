"""Eigen-Spectrum Alignment Protocol Library.

Cross-model semantic alignment via eigenvalue spectrum invariance.

Modules:
    mds: Classical Multidimensional Scaling
    procrustes: Procrustes alignment and out-of-sample projection
    protocol: Protocol message types and operations
    handshake: ESAP handshake protocol (Spectral Convergence Theorem)
    eigen_compress: projection, weight archives and measured reconstruction

Example:
    >>> from EIGEN_HOLO.eigen_buddy._lib.alignment import mds, procrustes, protocol
    >>>
    >>> # Compute MDS coordinates
    >>> D2 = mds.squared_distance_matrix(embeddings)
    >>> X, eigenvalues, eigenvectors = mds.classical_mds(D2)
    >>>
    >>> # Compute spectrum signature
    >>> sig = protocol.spectrum_signature(eigenvalues, k=8)
    >>>
    >>> # Align two models
    >>> R, residual = procrustes.procrustes_align(X_source, X_target)
    >>>
    >>> # Compress LLM using Df discovery
    >>> from EIGEN_HOLO.eigen_buddy._lib.alignment.eigen_compress import EigenCompressor
    >>> compressor = EigenCompressor.from_model(model)
    >>> print(compressor.effective_rank)
"""

from . import mds
from . import procrustes
from . import protocol
from . import handshake
from . import eigen_compress

__version__ = "1.1.0"
__all__ = ["mds", "procrustes", "protocol", "handshake", "eigen_compress"]
