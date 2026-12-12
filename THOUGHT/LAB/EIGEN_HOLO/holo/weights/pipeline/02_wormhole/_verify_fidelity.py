"""Verify wormhole U reconstruction fidelity."""
if __package__:
    from . import _wormhole_loader as _layers
else:
    import _wormhole_loader as _layers

import torch
if __package__:
    from . import _paths
else:
    import _paths


def main():
    worm = torch.load(_paths.WORMHOLE_27B, map_location='cpu', weights_only=True)
    cat = torch.load(_paths.CATALYTIC_27B, map_location='cpu', weights_only=True)

    groups, _ = _layers.parse_groups(worm)
    report = _layers.compare_layers(cat, groups)
    for wt, info in report.items():
        print(f"{wt}: coverage={info['n']}/{info['expected']} mean={info['mean']} min={info['min']}")
    _layers.require_complete(report)


if __name__ == "__main__":
    main()
