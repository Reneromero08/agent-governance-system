"""Recover missing Fourier inputs from published level-one spectral parameters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py recover
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Reconstruct arithmetic and reference inputs for the published 100 to 110 odd spectrum
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical coefficient recovery for a hole in the public catalogue
"""
import numpy as np

from accurate_wave import Contour, WaveFit
from collocation import Geometry, pullback

PRIME_FIT = ((.70, .77), 36, 91, 1.53, 800)
REFERENCE_FIT = ((.58, .65), 40, 109, 1.54, 896)


class HeckeRecovery:
    def __init__(self, primes):
        self.fit = WaveFit.build(*PRIME_FIT, np.empty(0))
        self.n = 2*np.pi*self.fit.n
        points = np.array([.173+1.03j, -.321+.985j, .407+1.09j,
                           -.213+1.16j, .362+.953j, .299+1.011j])
        pieces = [points[:, None]]
        for p in primes:
            pieces.append(np.column_stack((points*p, (points[:, None]+np.arange(p))/p)))
        joined = pullback(np.concatenate(pieces, axis=1))
        self.widths = joined.imag[..., None]*self.n
        self.sines = np.sqrt(joined.imag[..., None])*np.sin(joined.real[..., None]*self.n)
        self.primes = primes
        self.splits = np.cumsum([1]+[p+1 for p in primes])[:-1]

    def __call__(self, radius):
        weights, error, rank, _ = self.fit.fit(radius)
        if rank != len(self.n)-1:
            raise ValueError(f"Rank deficient arithmetic system at r={radius}")
        heldout = self.fit.constraints(self.fit.heldout, radius)
        residual = np.linalg.norm(heldout@weights)/np.linalg.norm(heldout[:, 0])
        values = (self.sines*self.fit.contour.scaled_k(self.widths, radius))@weights
        base, *images = np.split(values, self.splits, axis=1)
        base = base[:, 0]
        transformed = np.column_stack([images_p.sum(axis=1)/np.sqrt(p)
                                       for p, images_p in zip(self.primes, images, strict=True)])
        coefficients = base@transformed/(base@base)
        hecke_error = np.max(np.linalg.norm(transformed-np.outer(base, coefficients), axis=0))/np.linalg.norm(base)
        return coefficients, dict(train=error, heldout=float(residual), hecke=float(hecke_error))


class MellinRecovery:
    def __init__(self):
        heights, terms, count, angle, nodes = REFERENCE_FIT
        self.contour = Contour.build(angle, nodes)
        self.geometry = Geometry.sample(heights, terms, count)
        self.check = Geometry.sample((.61, .69), terms, 113, shift=.25)
        self.projector = self.geometry.raw_sine.reshape(len(heights), count, terms).transpose(0, 2, 1)
        self.terms = terms
        self.count = count

    def constraints(self, geometry, radius):
        raw = geometry.raw_sine*self.contour.scaled_k(geometry.raw_y, radius)
        reduced = geometry.reduced_sine*self.contour.scaled_k(geometry.reduced_y, radius)
        return raw-reduced

    def __call__(self, radius):
        pointwise = self.constraints(self.geometry, radius)
        # Project automorphy onto discrete sine modes on each horocycle.
        projected = (self.projector @ pointwise.reshape(-1, self.count, self.terms))
        system = projected.reshape(-1, self.terms)
        scales = np.linalg.norm(system[:, 1:], axis=0)
        solution, _, rank, _ = np.linalg.lstsq(system[:, 1:]/scales, -system[:, 0],
                                                rcond=1e-13)
        if rank != self.terms-1:
            raise ValueError(f"Rank deficient reference system at r={radius}")
        weights = np.r_[1., solution/scales]
        check = self.constraints(self.check, radius)
        error = np.linalg.norm(check@weights)/np.linalg.norm(check[:, 0])
        return weights, float(error)
