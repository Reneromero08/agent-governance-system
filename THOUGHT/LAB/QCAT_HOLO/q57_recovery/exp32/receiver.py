"""A receiver compiler. Its only quantum inputs at run time are surviving wires.

The compiler sees a public isometry list, never a signal or a reference.
Each program entry acts on a prefix of the survivor register. After the
last entry the first qubit is the answer. All other outputs are discarded.
"""
from dataclasses import dataclass

import numpy as np

from ..circuits import require


def terminal(w, steps=128):
    """w[s,a,e] encodes basis a on compressed survivor s and hidden e."""
    v = w.reshape(8, 2, 4)
    g = np.eye(4, dtype=complex) / 2
    for step in range(1, steps+1):
        target = np.einsum("fe,sae->afs", g, v.conj()).reshape(8, 8)
        u, _, vh = np.linalg.svd(target, full_matrices=False)
        d = u @ vh
        overlap = np.einsum("afs,sae->fe", d.reshape(2, 4, 8), v)
        nxt = overlap / np.linalg.norm(overlap)
        if np.linalg.norm(g - nxt) < 1e-12:
            break
        g = nxt
    return d, step


@dataclass(frozen=True)
class Program:
    maps: tuple
    steps: int
    orthogonality: float

    def bill(self):
        return dict(steps=self.steps, orthogonality=self.orthogonality,
                    maps=len(self.maps), program_bytes=sum(m.nbytes for m in self.maps),
                    largest_input=max(m.shape[1] for m in self.maps))


def compile_receiver(public, method):
    """Left-canonicalize the survivor code. R has columns (logical, interior)."""
    require(method in ("qr", "schmidt", "polar", "dense"), "method")
    require(len(public) >= 3, "need at least three emissions")
    maps = []
    if method == "dense":
        # Conventional explicit vector per basis input; one direct receiver.
        state = np.eye(4, dtype=complex).reshape(2, 2, 4) / np.sqrt(2)
        for t in public:
            state = (state @ t.reshape(8, 4).T).reshape(2, -1, 4, 2)
            state = state.swapaxes(-1, -2).reshape(2, -1, 4)
        w = state.swapaxes(0, 1).reshape(-1, 8)
        q, r = np.linalg.qr(w, mode="reduced")
        maps.append(q.conj().T)
    else:
        r = np.eye(4, dtype=complex).reshape(2, 2, 4).swapaxes(0, 1)/np.sqrt(2)
        for j, t in enumerate(public):
            w = np.einsum("iak,exk->ixae", r.reshape(-1, 2, 4), t).reshape(-1, 8)
            if j < 2:  # Retain Bob's half and two emissions as raw wires.
                r = w
                continue
            if method == "qr":
                q, r = np.linalg.qr(w, mode="reduced")
            else:
                q, singular, vh = np.linalg.svd(w, full_matrices=False)
                r = singular[:, None] * vh
            maps.append(q.conj().T)
    d, steps = terminal(r, 1 if method == "polar" else 128)
    maps[-1] = d @ maps[-1]
    error = float(np.max(np.abs(np.stack([m @ m.conj().T for m in maps]) - np.eye(8))))
    return Program(tuple(maps), steps, error)


def receive_density(program, rho):
    """Linear CPTP extension, including off-support weight. No branch renormalization."""
    require(rho.ndim == 2 and rho.shape[0] == rho.shape[1], "receiver density shape")
    total = np.trace(rho)
    for m in program.maps:
        side = rho.shape[0]
        width = m.shape[1]
        require(side % width == 0, "invalid program width")
        out = (side // width) * m.shape[0]
        left = (m @ rho.reshape(width, -1)).reshape(out, side)
        rho = (m.conj() @ left.T.reshape(width, -1)).reshape(out, out).T
    require(rho.shape == (8, 8), "unconsumed wires")
    rejected = total - np.trace(rho)
    answer = np.trace(rho.reshape(2, 4, 2, 4), axis1=1, axis2=3)
    return answer + rejected*np.eye(2)/2, rejected
