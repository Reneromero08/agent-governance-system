"""Predict a particular channel without acting on an encoded message."""
import numpy as np
from .circuits import require


def cone(n, erased):
    """Go upwards first. At each level only the requested child leg set is retained."""
    want = set(erased)
    layers = []
    while n > 1:
        pairs = set()
        if n > 2:
            for j in want:
                pairs.add(j if j % 2 else (j-1) % n)
        before = want if n == 2 else pairs | {(k+1) % n for k in pairs}
        parents = sorted({j//2 for j in before})
        layers.append((n, parents, sorted(pairs), sorted(want)))
        n //= 2
        want = set(parents)
    require(want == {0}, "missing input")
    return layers[::-1]


def block(gates, spec):
    """A small isometry in [kept output, exit wire, parent] order."""
    w, parents, operations, keep = spec
    legs = [j for p in parents for j in (2*p, 2*p+1)]
    mat = gates[w,"W",parents[0]]
    for p in parents[1:]:
        mat = np.kron(mat, gates[w,"W",p])
    t = mat.reshape((2,)*len(legs)+(-1,))
    for k in operations:
        axes = [legs.index(k),legs.index((k+1)%w)]
        x = np.moveaxis(t, axes, (0,1))
        y = gates[w,"U",k] @ x.reshape(4,-1)
        t = np.moveaxis(y.reshape(x.shape), (0,1), axes)
    perm = [legs.index(j) for j in keep] + [i for i,j in enumerate(legs) if j not in keep]
    return t.transpose(perm+[len(legs)]).reshape(1 << len(keep), -1, 1 << len(parents))


def evaluate(gates, n, erased, method):
    """Compare discarding completed wires now with simply keeping the pure state."""
    specs = cone(n, erased)
    bell = np.eye(2, dtype=complex)/np.sqrt(2.)
    if method == "marginal":
        rho = np.outer(bell.ravel(), bell.ravel())
        peak = rho.size
    else:
        require(method == "vector", "unknown predictor")
        psi = bell
        peak = psi.size
    widths, touched, gate_bytes = [], 0, 0
    for spec in specs:
        w, parents, pairs, keep = spec
        t = block(gates, spec)
        d, f, p = t.shape
        touched += len(parents) + len(pairs)
        gate_bytes += 16*(8*len(parents)+16*len(pairs))
        widths.append([len(parents),len(keep),f.bit_length()-1])
        if method == "marginal":
            # A[a,x,i] rho[r,i,s,j] conj(A[b,x,j]) -> rho'[r,a,s,b].
            # Trace x immediately. No joint density matrix of the expanded layer.
            a = t.reshape(d*f,p)
            u = (a @ rho.reshape(2,p,2*p)).reshape(2,d,f,2,p)
            v = u.transpose(0,1,3,2,4).reshape(4*d,f*p)
            out = v @ t.conj().reshape(d,f*p).T
            rho = out.reshape(2*d,2*d)
            peak = max(peak, t.size, u.size, rho.size)
        else:
            # Active sites first, then reference and the untouched exit registers.
            psi = (t.reshape(d*f,p) @ psi).reshape(d,-1)
            peak = max(peak, t.size, psi.size)
    if method == "marginal":
        gram = rho.T
    else:
        mat = psi.reshape(d,-1,2).transpose(1,2,0).reshape(-1,2*d)
        gram = mat.conj().T @ mat
    stat = dict(widths=widths, touched=touched, gate_bytes=gate_bytes,
                largest_elements=max(peak,gram.size), gram_elements=gram.size)
    return from_gram(gram), stat


def from_gram(gram):
    """Return the normalized reference/output density matrix, ordered R then output."""
    require(abs(np.trace(gram)-1)<1e-10 and np.max(np.abs(gram-gram.conj().T))<1e-10, "bad gram")
    ev, vec = np.linalg.eigh((gram+gram.conj().T)*0.5)
    require(ev.min() >= -1e-10, "indefinite gram")
    root = (vec*np.sqrt(np.maximum(ev,0)))@vec.conj().T
    d = gram.shape[0]//2
    amplitudes = root.reshape(2,d,2,d).transpose(2,0,1,3).reshape(4,-1)
    return amplitudes@amplitudes.conj().T


def dense(gates, n):
    """Full direct rival. Prepare once for the pair of losses."""
    require(n <= 16, "dense service cap")
    state = np.eye(2, dtype=complex)/np.sqrt(2.)
    for (w,kind,k),gate in gates.items():
        if kind == "W":
            i = 1+2*k
            u = np.tensordot(gate.reshape(2,2,2), state, axes=([2],[i]))
            state = np.moveaxis(u,(0,1),(i,i+1))
        else:
            axes = (k+1,(k+1)%w+1)
            v = np.moveaxis(state,axes,(0,1))
            state = np.moveaxis((gate@v.reshape(4,-1)).reshape(v.shape),(0,1),axes)
    return state


def dense_answer(psi, erased):
    small = [0]+[i+1 for i in erased]
    perm = [i for i in range(psi.ndim) if i not in small]+small
    w = psi.transpose(perm).reshape(-1,2**len(small))
    gram = w.conj().T@w
    return from_gram(gram), dict(largest_elements=psi.size, gram_elements=gram.size)
