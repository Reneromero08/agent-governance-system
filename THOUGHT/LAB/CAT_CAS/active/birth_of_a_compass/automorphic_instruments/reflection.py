"""Infer the spectral parameter from the oddness of an inverse Mellin transform.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import numpy as np
from scipy.optimize import minimize_scalar

from prime_observer import Dirichlet, gamma_log, nodes


def fit_parameter(series):
    u = np.arange(5)*.08
    t = np.arange(-576, 577)/8.
    s = 2.5+1j*t
    df = series.evaluate(s)
    samples = np.r_[-u[::-1], u[1:]]
    kernel = np.exp(-(s[:, None]-.5)*samples)
    weights = np.ones(len(t))
    weights[[0, -1]] *= .5

    def residual(r):
        spectrum = df*np.exp(gamma_log(s, r)-gamma_log(2.5, r).real)*weights
        profile = (spectrum @ kernel).real
        return float(np.linalg.norm(profile+profile[::-1])**2/(profile@profile))

    grid = np.arange(32, 89)/4
    losses = np.array([residual(r) for r in grid])
    candidates = [(float(losses[j]), float(grid[j])) for j in (0, len(grid)-1)]
    for j in range(1, len(grid)-1):
        if losses[j] <= min(losses[j-1], losses[j+1]):
            fitted = minimize_scalar(residual, bounds=(grid[j-1], grid[j+1]), method="bounded",
                                     options={"xatol": 1e-11})
            candidates.append((float(fitted.fun), float(fitted.x)))
    loss, r = min(candidates)
    return r, loss


def critical_function(series, r):
    line, weight = nodes(2., 8)

    def evaluate(t):
        s = .5+1j*np.asarray(t)
        arguments = s[:, None]+line
        # The fixed root grid reuses ordinates across quadrature rows.
        unique, gather = np.unique(arguments.ravel(), return_inverse=True)
        dl = series.evaluate(unique)[gather].reshape(arguments.shape)
        gamma = np.exp(gamma_log(arguments, r)-gamma_log(s, r).real[:, None])
        return 2*np.sum(gamma*dl*weight, axis=1).imag
    return evaluate


def construct(primes, values):
    series = Dirichlet(primes, values)
    fitted, loss = fit_parameter(series)
    return critical_function(series, fitted), dict(fitted_r=round(fitted, 9), residual=loss)
