#!/usr/bin/env python3
"""train.py - Fast CPU-Only (0% GPU!) Trainer & Anti-Shortcut Evaluator for EigenBuddy-1M."""
from __future__ import annotations

import time
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from .model import EigenBuddyTorus1M
from .tasks import make_arith_datasets, make_os_dataset


@torch.no_grad()
def evaluate_model(
    model: EigenBuddyTorus1M,
    os_test: Dict[str, torch.Tensor],
    ar_test: Dict[str, torch.Tensor],
) -> Dict[str, Any]:
    model.eval()
    t0 = time.perf_counter()
    r_log, p_log = model.forward_os(os_test["q_theta"], os_test["slot_theta"], os_test["slot_scalars"])
    os_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(os_test["y_policy"]))

    p_pred = p_log.argmax(dim=-1)
    y_p = os_test["y_policy"]
    policy_acc = float((p_pred == y_p).float().mean().item())
    per_class = {}
    for cid, name in enumerate(("ACT", "PROBE", "ABSTAIN_CONFLICT", "ABSTAIN_MISSING")):
        m = (y_p == cid)
        per_class[name] = round(float((p_pred[m] == cid).float().mean().item()), 4)

    rmask = os_test["route_mask"] > 0.5
    r_pred = r_log.argmax(dim=-1)
    route_acc = float((r_pred[rmask] == os_test["y_route"][rmask]).float().mean().item())
    # Specifically check multi-hop PROBE routing (where IDF-only fails!)
    pmask = (y_p == 1)
    probe_route_acc = float((r_pred[pmask] == os_test["y_route"][pmask]).float().mean().item())

    # Exact held-out Z/64Z catalytic ring arithmetic
    a_log = model.forward_arith(ar_test["a"], ar_test["b"], ar_test["d_tape"], ar_test["op_id"])
    arith_acc = float((a_log.argmax(dim=-1) == ar_test["y"]).float().mean().item())
    # Specifically verify catalytic tape-invariance (ops 2 & 3 with random dirty tape d_tape!)
    cat_mask = ar_test["op_id"] >= 2
    cat_arith_acc = float((a_log[cat_mask].argmax(dim=-1) == ar_test["y"][cat_mask]).float().mean().item())

    # Negative-control baselines on identical held-out os_test!
    sc = os_test["slot_scalars"]
    idf_only_pred = sc[:, :, 1].argmax(dim=-1)
    idf_only_route = float((idf_only_pred[rmask] == os_test["y_route"][rmask]).float().mean().item())
    idf_only_probe = float((idf_only_pred[pmask] == os_test["y_route"][pmask]).float().mean().item())

    # Naive threshold policy: ACT if max(0.55*sim + 0.45*idf) > 0.50 else ABSTAIN_MISSING
    naive_score = (0.55 * sc[:, :, 0] + 0.45 * sc[:, :, 1]).max(dim=-1).values
    naive_pred = torch.where(naive_score > 0.50, torch.zeros_like(y_p), torch.full_like(y_p, 3))
    naive_policy_acc = float((naive_pred == y_p).float().mean().item())

    return {
        "n_params": model.param_count(),
        "policy_acc": round(policy_acc, 4),
        "policy_per_class": per_class,
        "route_acc": round(route_acc, 4),
        "probe_multihop_route_acc": round(probe_route_acc, 4),
        "arith_heldout_acc": round(arith_acc, 4),
        "catalytic_peel_arith_acc": round(cat_arith_acc, 4),
        "baseline_naive_threshold_policy_acc": round(naive_policy_acc, 4),
        "baseline_idf_only_route_acc": round(idf_only_route, 4),
        "baseline_idf_only_probe_acc": round(idf_only_probe, 4),
        "cpu_latency_ms_per_query": round(os_ms, 4),
    }


def train_eigenbuddy_cpu(
    epochs: int = 16,
    n_os_train: int = 3200,
    n_os_test: int = 800,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 40201,
) -> Tuple[EigenBuddyTorus1M, Dict[str, Any]]:
    """Train EigenBuddy-1M cleanly on CPU (0% GPU!) in <30 seconds on Ryzen 9 5900X."""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    # Limit CPU threads slightly so desktop stays totally responsive during training!
    torch.set_num_threads(min(8, max(2, torch.get_num_threads())))

    os_train = make_os_dataset(n_os_train, seed=seed)
    os_test = make_os_dataset(n_os_test, seed=seed + 999)
    ar_train, ar_test = make_arith_datasets(seed=seed + 17)

    model = EigenBuddyTorus1M()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_os = len(os_train["y_policy"])
    n_ar = len(ar_train["y"])

    for _ep in range(epochs):
        model.train()
        perm_os = torch.randperm(n_os)
        perm_ar = torch.randperm(n_ar)
        n_steps = max(n_os // batch_size, n_ar // batch_size)
        for st in range(n_steps):
            io_idx = perm_os[(st * batch_size) % n_os : ((st * batch_size) % n_os) + batch_size]
            ia_idx = perm_ar[(st * batch_size) % n_ar : ((st * batch_size) % n_ar) + batch_size]
            if len(io_idx) < 8 or len(ia_idx) < 8:
                continue

            opt.zero_grad(set_to_none=True)
            r_log, p_log = model.forward_os(
                os_train["q_theta"][io_idx],
                os_train["slot_theta"][io_idx],
                os_train["slot_scalars"][io_idx],
            )
            loss_p = F.cross_entropy(p_log, os_train["y_policy"][io_idx])
            rm = os_train["route_mask"][io_idx] > 0.5
            loss_r = F.cross_entropy(r_log[rm], os_train["y_route"][io_idx][rm]) if rm.any() else torch.tensor(0.0)

            a_log = model.forward_arith(
                ar_train["a"][ia_idx], ar_train["b"][ia_idx],
                ar_train["d_tape"][ia_idx], ar_train["op_id"][ia_idx],
            )
            loss_a = F.cross_entropy(a_log, ar_train["y"][ia_idx])
            loss = loss_p + 1.2 * loss_r + 1.2 * loss_a
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()

    metrics = evaluate_model(model, os_test, ar_test)
    metrics["train_wall_seconds"] = round(time.perf_counter() - t0, 2)
    metrics["device"] = "cpu (0% GPU)"
    return model, metrics
