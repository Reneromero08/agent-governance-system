"""Apply the frozen reflection fit with a widened spectral search interval.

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

from prime_observer import Dirichlet, gamma_log
from reflection import critical_function


@dataclass(frozen=True)
class ReflectionModel:
    kernel: np.ndarray
    line: np.ndarray
    spectrum: np.ndarray

    @classmethod
    def build(cls, series):
        u = np.arange(5)*.08
        line = 2.5+1j*np.arange(-576,577)/8
        coords = np.r_[-u[::-1],u[1:]]
        values = series.evaluate(line)
        values[[0,-1]] *= .5
        return cls(np.exp(-(line[:,None]-.5)*coords),line,values)

    def defect(self,r):
        factors = np.exp(gamma_log(self.line,r)-gamma_log(2.5,r).real)
        h = ((self.spectrum*factors)@self.kernel).real
        denominator = h@h
        return float(np.linalg.norm(h+h[::-1])**2/denominator) if denominator > 0 else np.inf

    def fit(self, maximum):
        grid = np.arange(32, 4*maximum+1)/4
        errors = np.array([self.defect(x) for x in grid])
        choices = [(float(errors[j]),float(grid[j])) for j in (0,len(grid)-1)]
        for j in range(1,len(grid)-1):
            if errors[j] <= min(errors[j-1],errors[j+1]):
                option = minimize_scalar(self.defect,bounds=(grid[j-1],grid[j+1]),
                                         method="bounded", options={"xatol":1e-11})
                choices.append((float(option.fun),float(option.x)))
        loss, r = min(choices)
        return r, loss


def prime_view(primes, coefficients, maximum=32, r=None):
    series = Dirichlet(primes,coefficients)
    if r is None:
        r, defect = ReflectionModel.build(series).fit(maximum)
    else:
        defect = None
    return critical_function(series,r), dict(r=round(float(r),10),defect=defect)
