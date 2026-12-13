"""Use the left null space of inner reflection pairs as an error measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast202.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import numpy as np

from band202 import P, TARGETS, require
from design import Q, STEPS, both, factor, kernel

METHODS = ("outer", "monitor", "reverse", "full")
OUT = 17


def system(x, r, w):
    require(len(x) == 11 and (P[11], *Q[:3]) == (37, 41, 43, 47), "Wrong columns")
    c, grad = factor(np.r_[x, w])
    # Up to n=96, missing primes occur linearly. 37 can also occur at 74.
    c[:, 0] -= w*grad[:, -1]
    columns = np.column_stack((grad[:, -1], c[:, 1:4]))
    u = np.r_[np.log(2*np.pi*41/r)+np.array(STEPS)/100, np.arange(12)/100]
    k, dk = kernel(u, r)
    h = both(k)
    weights = h@columns
    y = -h@c[:, 0]
    a, _, rank, _ = np.linalg.lstsq(weights[:OUT, 1:], (y-w*weights[:, 0])[:OUT], rcond=None)
    require(rank == 3, "Degenerate expansion point")
    for p, value in zip(Q[:3], a, strict=True):
        grad[2*p-1, 0] += value
    expansion = c[:, 0]+columns@np.r_[w, a]
    m = np.column_stack((weights, both(dk)@expansion))
    floor = 1e-11*(1+both(np.abs(k*expansion).sum(axis=1)))
    noise = np.column_stack((5e-7/np.sqrt(3)*(h@grad[:, :11]), h@c[:, 4:], np.diag(floor)))
    return np.r_[w, a, r], -h@expansion, m, noise


def inverse(m, noise):
    u, s, _ = np.linalg.svd(noise, full_matrices=False)
    require(s[-1] > 0, "Noise rank")
    whitener = u.T/s[:, None]
    design = whitener@m
    scale = np.linalg.norm(design, axis=0)
    q, _, rank, sv = np.linalg.lstsq(design/scale, whitener, rcond=None)
    require(rank == len(TARGETS), "Signal rank")
    q /= scale[:, None]
    residual = q@m-np.eye(rank)
    err = np.linalg.norm(scale[:, None]*residual/scale, ord=np.inf)
    return q, dict(condition=float(sv[0]/sv[-1]), left_error=float(err))


def project(m, noise, cut=OUT):
    inner = m[cut:]
    scaled = inner/np.linalg.norm(inner, axis=0)
    orth, sv, _ = np.linalg.svd(scaled, full_matrices=True)
    require(sv[-1] > 1e-12, "Inner rank")
    z = orth[:, m.shape[1]:].T
    a, diag = inverse(m[:cut], noise[:cut])
    u, b = a@noise[:cut], z@noise[cut:]
    left, s, right = np.linalg.svd(b, full_matrices=False)
    require(s[-1] > s[0]*1e-13, "Monitor rank")
    l = ((u@right.T)/s)@left.T
    v = l@b
    risk = np.sum(u*u, axis=1)
    size = np.sum(v*v, axis=1)
    gain = np.sum((u-v)**2, axis=1)
    loss = np.sum((u+v)**2, axis=1)
    full, diagnostics = inverse(m, noise)
    leak = np.max(np.abs(z@scaled))
    defect = np.max(np.abs(np.r_[(risk-gain-size)/risk, (loss-risk-3*size)/risk]))
    info = dict(outer=diag, full=diagnostics, rank=len(z), leakage=float(leak),
                distortion=np.max(np.abs(l@z@inner), axis=1).tolist(),
                pythagoras=float(defect), removed=size.tolist(),
                risks=dict(outer=risk.tolist(), monitor=gain.tolist(), reverse=loss.tolist(),
                           full=np.sum((full@noise)**2, axis=1).tolist()))
    return a, l, z, full, info


def estimate(x, r, w):
    center, y, m, noise = system(x, r, w)
    a, l, z, full, info = project(m, noise)
    outer = center+a@y[:OUT]
    residual = z@y[OUT:]
    shift = l@residual
    estimates = (outer, outer-shift, outer+shift, center+full@y)
    require(np.isfinite(estimates).all(), "Nonfinite estimate")
    return dict(center=center.tolist(), residual=residual.tolist(), shift=shift.tolist(), model=info,
                values={k: v.tolist() for k, v in zip(METHODS, estimates, strict=True)})
