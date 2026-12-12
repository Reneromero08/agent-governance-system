"""Predict critical roots from finitely many Hecke coefficients.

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
from scipy.special import loggamma

from roots import first_three


def dirichlet_coefficients(primes, values, limit=512):
    result = np.zeros(limit+1)
    result[1] = 1.
    for prime, val in zip(primes, values, strict=True):
        last, current, power = 1., val, prime
        while power <= limit:
            # Build p^k times existing integers free of the new prime.
            indices = np.arange(1, limit//power+1)
            indices = indices[indices % prime != 0]
            result[indices*power] = current*result[indices]
            last, current = current, val*current-last
            power *= prime
    return result[1:]


def gamma_log(s, r):
    return (loggamma((s+1+1j*r)/2) + loggamma((s+1-1j*r)/2)
            - s*np.log(np.pi))


class Dirichlet:
    def __init__(self, primes, values):
        coeff = dirichlet_coefficients(primes, values)
        used = coeff != 0.
        self.log_n = np.log(np.arange(1, len(coeff)+1)[used])
        self.coeff = coeff[used]

    def evaluate(self, s):
        return np.exp(-np.asarray(s)[..., None]*self.log_n) @ self.coeff


def nodes(real_shift, density):
    quadrature = np.arange(-18*density, 18*density+1)/density
    line = real_shift+1j*quadrature
    weight = np.exp((line/2)**2)/line/(density*2*np.pi)
    weight[[0, -1]] *= .5
    return line, weight


def fit_parameter(series, density=8):
    beta = np.array([2.5, 3., 3.5], dtype=complex)
    line, weight = nodes(4., density)
    s = beta[:, None]+line
    reflected = (1-beta[:, None])+line
    real = series.evaluate(beta).real
    a = series.evaluate(s)*weight
    b = series.evaluate(reflected)*weight

    def residual(r):
        g = gamma_log(beta, r).real[:, None]
        forward = np.sum(np.exp(gamma_log(s, r)-g)*a, axis=1)
        backward = np.sum(np.exp(gamma_log(reflected, r)-g)*b, axis=1)
        difference = ((forward-backward).real-real)/np.maximum(.2, np.abs(real))
        return float(difference @ difference)

    grid = np.arange(32, 89)/4
    losses = np.array([residual(r) for r in grid])
    minima = [(float(losses[j]), float(grid[j])) for j in (0, len(grid)-1)]
    for j in range(1, len(grid)-1):
        if losses[j] <= min(losses[j-1], losses[j+1]):
            fitted = minimize_scalar(residual, bounds=(grid[j-1], grid[j+1]), method="bounded",
                                     options={"xatol": 1e-11})
            minima.append((float(fitted.fun), float(fitted.x)))
    loss, fitted = min(minima)
    return fitted, loss


def critical(series, r, density):
    line, weight = nodes(2., density)

    def evaluate(t):
        s = .5+1j*np.asarray(t)
        pos = s[:, None]+line
        integral = np.sum(np.exp(gamma_log(pos, r)-gamma_log(s, r).real[:, None])
                          * series.evaluate(pos)*weight, axis=1)
        # Odd root number. The reflected integral is the complex conjugate.
        return 2*integral.imag

    return first_three(evaluate)


def predict(primes, values, supplied_r=None, density=8):
    series = Dirichlet(primes, values)
    if supplied_r is None:
        r, loss = fit_parameter(series, density)
    else:
        r, loss = supplied_r, None
    return dict(roots=critical(series, r, density), fitted_r=round(r, 9), residual=loss)
