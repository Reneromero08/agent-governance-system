"""Reconstruct a Maass waveform from a spectral parameter and modularity alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import roots_legendre


def pullback(strip):
    z = np.asarray(strip, dtype=complex).copy()
    for _ in range(32):
        z -= np.rint(z.real)
        inner = np.abs(z) < 1-1e-14
        if not inner.any():
            return z
        z[inner] = -1/z[inner]
    raise ValueError("Modular pullback did not terminate")


def scaled_k(arguments, r, order):
    """Evaluate exp(1.3*r) K_(ir)(x) with a radius-dependent contour shift."""
    original = np.asarray(arguments)
    widths, gather = np.unique(original.flatten(), return_inverse=True)
    theta = np.arcsin(np.minimum(np.sin(1.3), r/widths))
    points, quadrature = roots_legendre(order)
    t = (points+1)*2.5625
    envelope = np.exp(-(widths*np.cos(theta))[:, None]*np.cosh(t))
    phase = r*t - (widths*np.sin(theta))[:, None]*np.sinh(t)
    values = np.exp((1.3-theta)*r)*((envelope*np.cos(phase)) @ (2.5625*quadrature))
    return values[gather].reshape(original.shape)


@dataclass(frozen=True)
class Geometry:
    raw_y: np.ndarray
    reduced_y: np.ndarray
    raw_sine: np.ndarray
    reduced_sine: np.ndarray

    @classmethod
    def sample(cls, heights, terms, count, shift=.5):
        points = (np.arange(count)+shift)/count-.5
        raw = (points+1j*np.asarray(heights)[:,None]).ravel()
        reduced = pullback(raw)
        n = 2*np.pi*np.arange(1,terms+1)
        sine = lambda z: np.sqrt(z.imag)[:, None]*np.sin(np.outer(z.real,n))
        return cls(np.outer(raw.imag,n), np.outer(reduced.imag,n), sine(raw), sine(reduced))

    def constraints(self, r, quadrature):
        return (self.raw_sine*scaled_k(self.raw_y, r, quadrature) -
                self.reduced_sine*scaled_k(self.reduced_y, r, quadrature))


def coefficients(r, data, quadrature):
    system = data.constraints(r, quadrature)
    scale = np.linalg.norm(system[:,1:], axis=0)
    fit, _, rank, singular = np.linalg.lstsq(system[:,1:]/scale, -system[:,0], rcond=1e-13)
    weights = np.r_[1., fit/scale]
    residual = float(np.linalg.norm(system @ weights)/np.linalg.norm(system[:,0]))
    return weights, residual, int(rank), float(singular[0]/singular[-1])


def reconstruct(seed_r, grid, terms=24, quadrature=256):
    train = Geometry.sample((.46,.54),terms,64)
    refine = minimize_scalar(lambda u: coefficients(seed_r+u*1e-6, train, quadrature)[1],
                             bounds=(-.75,.75), method="bounded", options={"xatol":1e-5})
    r = seed_r+refine.x*1e-6
    weight, train_error, rank, condition = coefficients(r,train,quadrature)
    test = Geometry.sample((.49,.59),terms,64,shift=.25).constraints(r,quadrature)
    test_error = float(np.linalg.norm(test @ weight)/np.linalg.norm(test[:,0]))
    y = np.exp(grid)
    n = np.arange(1,terms+1)
    radial = scaled_k(2*np.pi*np.outer(y,n),r,quadrature)
    h = y**1.5*(radial@(n*weight))
    parity_error = float(abs(h[0])/np.max(abs(h)))
    h[0] = 0.
    return h/np.max(abs(h)), dict(r=float(r), first8=weight[:8].tolist(), rank=rank,
                 condition=condition, train_error=train_error, heldout_error=test_error,
                 parity_error=parity_error)
