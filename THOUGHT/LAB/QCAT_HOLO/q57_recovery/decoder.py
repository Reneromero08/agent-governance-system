"""Independent target. Contract individual wires and apply a survivor decoder."""
import numpy as np
from .circuits import require, TOL


def wiring(n):
    """Unique identifiers for every gate port, including both outputs of a mix."""
    labels = [0]
    next_id = 1
    operations = []
    while len(labels)<n:
        width = len(labels)*2
        layer = []
        for i, src in enumerate(labels):
            pair = (next_id,next_id+1)
            operations.append(((width,"W",i),(src,),pair))
            next_id += 2
            layer.extend(pair)
        labels = layer
        if width == 2:
            continue
        for k in range(1,width,2):
            j = (k+1)%width
            pair = (next_id,next_id+1)
            operations.append(((width,"U",k),(labels[k],labels[j]),pair))
            next_id += 2
            labels[k],labels[j] = pair
    return operations,labels


def encoded(gates, n, subset=None):
    """A reduced vector retains every wire exiting the backwards dependency graph."""
    require(subset is not None or n<=16, "no large dense states")
    operations, outputs = wiring(n)
    required = set(outputs[i] for i in subset) if subset is not None else set(outputs)
    kept = []
    for op in reversed(operations):
        key, inputs, pair = op
        if not required.isdisjoint(pair):
            kept.append(op)
            required.difference_update(pair)
            required.update(inputs)
    require(required=={0}, "invalid wire reduction")
    labels = [-1,0]
    state = np.array([1.,0.,0.,1.],dtype=complex)/np.sqrt(2)
    for key, inputs, pair in reversed(kept):
        other = [j for j in labels if j not in inputs]
        perm = [labels.index(j) for j in other+list(inputs)]
        x = state.reshape((2,)*len(labels)).transpose(perm).reshape(-1, 2**len(inputs))
        state = x @ gates[key].T
        labels = other+list(pair)
        require(len(labels)<=21, "vector bound")
    return state,labels,outputs,len(kept)


def decode(encoded_state, loss):
    """The right index of W labels reference and erasure. P† acts only on the left."""
    state,labels,outputs,count = encoded_state
    latent = [-1]+[outputs[i] for i in loss]
    order = [j for j in labels if j not in latent]+latent
    perm = [labels.index(j) for j in order]
    w = state.reshape((2,)*len(labels)).transpose(perm).reshape(-1,1 << len(latent))
    u,_,vh = np.linalg.svd(w, full_matrices=False)
    polar = u@vh
    decoded = polar.conj().T @ w
    support_error = float(np.linalg.norm(polar@decoded-w))
    require(support_error<TOL,"decoder discarded signal")
    # Keep the reference and logical output. Sum out both unused registers.
    d = 1 << len(loss)
    result = np.einsum("axby,cxdy->badc",decoded.reshape(2,d,2,d),
                       decoded.conj().reshape(2,d,2,d)).reshape(4,4)
    return result,dict(support_error=support_error, rows=w.shape[0], columns=w.shape[1],
                       wires=len(labels), gates=count, largest_elements=state.size)
