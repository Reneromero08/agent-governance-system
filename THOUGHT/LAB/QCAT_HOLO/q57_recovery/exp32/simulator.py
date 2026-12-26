"""Outside verifier. The reference and source are never passed to the receiver."""
import hashlib

import numpy as np

from ..circuits import digest, require
from .receiver import receive_density

BELL = np.eye(2, dtype=complex) / np.sqrt(2)


def generator(root, n, index, label):
    key = f"{root}/{n}/{index}/{label}".encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest(), "big"))


def haar(rng, rows, cols):
    shape = rows, cols
    q, r = np.linalg.qr(rng.normal(size=shape) + 1j*rng.normal(size=shape))
    d = r.diagonal()
    return q * (d / np.abs(d))


def public_code(root, n, index, label="encoder"):
    rng = generator(root, n, index, label)
    code = np.stack([haar(rng, 8, 4) for _ in range(n)]).reshape(n, 4, 2, 4)
    v = code.reshape(n, 8, 4)
    require(np.max(np.abs(v.conj().transpose(0, 2, 1) @ v - np.eye(4))) < 1e-12,
            "invalid sender isometry")
    return code


def secrets(root, n, index):
    rng = generator(root, n, index, "messages")
    return [haar(rng, 2, 1) for _ in range(2)]


def packet_id(code):
    return digest(code.astype("<c16", copy=False).tobytes())


def literal(code, program, probes):
    """Prepare each signal, trace the two interior wires, then run Bob alone."""
    require(len(code) <= 8, "materialization limit")

    def send(x):
        # Tensor order is reference, interior, survival prefix.
        a = np.kron(x.T, np.eye(2)).reshape(x.shape[1], 2, 2, 2)
        state = a.transpose(0, 2, 1, 3).reshape(x.shape[1], 4, 2)/np.sqrt(2)
        for t in code:
            state = np.einsum("exk,rkp->repx", t, state).reshape(x.shape[1], 4, -1)
        # Compute the reduced density in reference blocks. Make standalone
        # contiguous copies. No Kraus branch label or amplitudes go to Bob.
        z, _, side = state.shape
        full = state.transpose(0, 2, 1).reshape(z*side, 4)
        reduced = (full @ full.conj().T).reshape(z, side, z, side)
        return [[reduced[i, :, j, :].copy() for j in range(z)] for i in range(z)]

    def run(x):
        blocks = send(x)
        size = len(blocks)
        out = np.empty((size, 2, size, 2), dtype=complex)
        miss = np.empty((size, size), dtype=complex)
        for i, row in enumerate(blocks):
            for j, block in enumerate(row):
                require(block.base is None, "block aliases sender data")
                out[i, :, j, :], miss[i, j] = receive_density(program, block)
        return out.reshape(size*2, size*2), miss

    # Reorder results at the verifier only.
    return [run(x) for x in [BELL, *probes]]


def stream(code, program, probes):
    """Exact disjoint-wire simulation. Hidden axes are spectators to each map.

    Bob's prefix operation commutes with every subsequent sender operation.
    Failed support weight goes to the erasure output including its original
    reference marginal. No lost qubit, purification index or message controls
    a receiver operation.
    """
    require(len(program.maps) == len(code)-2, "need one fold per arriving wire after two")

    def run(x):
        z = x.shape[1]
        state = np.zeros((4, 2, z), dtype=complex)
        state[::2, 0] = state[1::2, 1] = x / np.sqrt(2)
        for j, gate in enumerate(code):
            # Sender acts only on the live interior. Bob receives its last bit.
            packet = (gate.reshape(8, 4) @ state.reshape(4, -1))
            packet = packet.reshape(4, 2, -1, z).transpose(0, 2, 1, 3).reshape(4, -1, z)
            if j >= 2:
                # The same matrix multiplies every unobservable component.
                state = program.maps[j-2] @ packet
            else:
                state = packet
        # Both interior and syndrome are traced by the outside verifier.
        kept = state.reshape(4, 2, 4, z).transpose(3, 1, 0, 2).reshape(2*z, -1)
        result = kept @ kept.conj().T
        miss = x.T @ x.conj() - np.trace(result.reshape(z, 2, z, 2), axis1=1, axis2=3)
        return result + np.kron(miss, np.eye(2)/2), miss

    return [run(x) for x in [BELL, *probes]]


def bell(choi):
    v = BELL.ravel()
    return float((v @ choi @ v).real)


def pack(a):
    return np.stack((a.real, a.imag), axis=-1).tolist()


def unpack(a):
    b = np.array(a)
    return b[..., 0] + 1j*b[..., 1]


def maxabs(a):
    return float(np.max(np.abs(a)))


def check(outputs, probes, allow_miss=False):
    choi, miss = outputs[0]
    err, fidelity = 0., []
    for result, reject in outputs:
        err = max(err, abs(np.trace(result)-1), maxabs(result-result.conj().T),
                  -np.linalg.eigvalsh(result).min(), -np.linalg.eigvalsh(reject).min())
        if not allow_miss:
            err = max(err, maxabs(reject))
    err = max(err, maxabs(np.trace(choi.reshape(2, 2, 2, 2), axis1=1, axis2=3)-np.eye(2)/2))
    for (out, _), psi in zip(outputs[1:], probes, strict=True):
        rho = psi @ psi.conj().T
        expected = 2*np.einsum("ij,iajb->ab", rho, choi.reshape(2, 2, 2, 2))
        err = max(err, maxabs(expected-out))
        fidelity.append(float(np.trace(out @ rho).real))
    return dict(choi=pack(choi), bell=bell(choi), messages=fidelity,
                message_outputs=[pack(a) for a, _ in outputs[1:]],
                rejection=float(np.trace(miss).real), error=float(err))
