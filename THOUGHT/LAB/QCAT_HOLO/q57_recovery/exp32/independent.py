"""Small complementary-channel verifier independent of the receiver compiler."""
import numpy as np


def root(x):
    d, u = np.linalg.eigh((x+x.conj().T)/2)
    return (u * np.sqrt(np.maximum(0., d))) @ u.conj().T


def complementary(code):
    # Build the (reference, hidden) state directly by tracing each emitted
    # wire. The initial hidden qubits are the diary and half of a Bell pair.
    phi = np.eye(2).ravel()/np.sqrt(2)
    state = np.kron(np.outer(phi, phi), np.eye(2)/2)
    for gate in code:
        # Independent Kraus sum, no survivor amplitudes or decoding gates.
        ops = np.kron(np.eye(2), gate.transpose(1, 0, 2))
        state = np.sum(ops @ state @ ops.conj().transpose(0, 2, 1), axis=0)
    return state


def partial(x, n):
    return np.trace(x.reshape(2, n, 2, n), axis1=0, axis2=2)


def dual(w, d):
    """Feasible dual upper estimate for arbitrary trace-preserving recovery.

    C is the Bell-overlap coefficient. J is the conjugated, unnormalized
    Choi matrix of the decoder. tr_output J = I. Shift the Hermitian part
    of tr_output(C J) by the worst constraint residual to make I x Y >= C.
    """
    code = w.reshape(8, 2, 4).transpose(1, 0, 2).reshape(16, 4)
    c = code @ code.conj().T/4
    vec = d.reshape(2, 4, 8).transpose(0, 2, 1).reshape(16, 4).conj()
    j = vec @ vec.conj().T
    y = partial(c @ j, 8)
    y = (y+y.conj().T)/2
    defect = float(max(0., -np.linalg.eigvalsh(np.kron(np.eye(2), y)-c).min()))
    y = y + (defect + 1e-12)*np.eye(8)
    return dict(upper=float(min(1., np.trace(y).real)), dual_shift=defect,
                primal=float(np.trace(c @ j).real),
                tp_error=float(np.max(np.abs(partial(j, 8)-np.eye(8)))))


def verify(code):
    re = complementary(code)
    re_root = root(re)
    product = np.kron(np.eye(2)/2, partial(re, 4))
    fixed = float(np.trace(root(re_root @ product @ re_root)).real**2)
    # Canonical purification of the small Gram. Any actual code is related
    # to this one by an isometry on receiver support.
    w = np.sqrt(2)*re_root.T
    env = np.eye(4)/2
    for i in range(128):
        centered = np.kron(np.eye(2), env) @ w.conj().T
        left, _, right = np.linalg.svd(centered)
        d = left @ right
        transformed = d @ w
        z = partial(transformed, 4)
        score = float(np.linalg.norm(z)**2/4)
        if i == 0:
            polar = score
        nxt = z / np.linalg.norm(z)
        if np.linalg.norm(nxt-env) < 1e-12:
            break
        env = nxt
    certificate = dual(w, d)
    # Build Choi directly from the transformed coefficient matrix.
    a = transformed.reshape(2, 4, 2, 4).transpose(2, 0, 1, 3).reshape(4, 16)
    choi = a @ a.conj().T/2
    err = max(abs(np.trace(re)-1), abs(certificate["primal"]-score),
              certificate["tp_error"], score-certificate["upper"], fixed-score)
    return dict(fixed=fixed, polar=polar, optimized=score, **certificate,
                check=float(err), rank=int(np.count_nonzero(np.linalg.eigvalsh(re) > 1e-11))), choi
