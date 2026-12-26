"""Exact registered CPU tensor comparison for handoffs. No forward pass or checkpoint loads."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Difference:
    name: str
    reason: str
    first_element: int | None = None


def _entries(model):
    import torch

    if not isinstance(model, torch.nn.Module):
        raise TypeError("Expected a PyTorch module")
    saved = model.state_dict(keep_vars=True)
    entries, aliases = {}, {}
    for kind, tensors in (("parameter", model.named_parameters(remove_duplicate=False)),
                          ("buffer", model.named_buffers(remove_duplicate=False))):
        for name, t in tensors:
            if (t.device.type != "cpu" or t.layout != torch.strided or t.is_quantized
                    or t.is_nested or t.is_conj() or t.is_neg()):
                raise ValueError(f"Unsupported tensor {name}. Use ordinary dense CPU tensors")
            if name in entries or (kind == "parameter" and name not in saved):
                raise ValueError(f"Ambiguous or missing registration {name}")
            if name in saved and saved[name] is not t:
                raise ValueError(f"Custom state mapping for {name}")
            meta = (kind, name in saved, t.requires_grad, t.dtype, tuple(t.shape),
                    aliases.setdefault(id(t), name))
            entries[name] = (meta, t.detach())
    if saved.keys() - entries.keys():
        raise ValueError("Unrecognized extra state requires a dedicated comparator")
    if not entries:
        raise ValueError("No registered tensors to compare")
    return entries


def _rows(t):
    import torch

    return t.contiguous().reshape(-1).view(torch.uint8).reshape(t.numel(), t.element_size())


def differences(before, after):
    """Report every changed name and its first differing flat element, including signed zero."""
    left, right = _entries(before), _entries(after)
    changes = []
    for name in sorted(left.keys() | right.keys()):
        if name not in left or name not in right:
            changes.append(Difference(name, "added" if name in right else "missing"))
            continue
        a, x = left[name]
        b, y = right[name]
        if a != b:
            labels = ("role", "persistence", "requires_grad", "dtype", "shape", "tied name")
            changes.append(Difference(name, ", ".join(k for k, i, j in zip(labels, a, b) if i != j)))
            continue
        u, v = _rows(x), _rows(y)
        # Bound the temporary mismatch mask even for a dense embedding table.
        for start in range(0, len(u), 65536):
            diff = (u[start:start+65536] != v[start:start+65536]).any(dim=1)
            if diff.any():
                first = start + int(diff.nonzero()[0, 0])
                changes.append(Difference(name, a[0] + " bytes", first))
                break
    return tuple(changes)


def require_same_state(before, after):
    changes = differences(before, after)
    if changes:
        raise ValueError(f"Registered state differs: {changes}")
