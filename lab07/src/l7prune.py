"""Pruning utilities: global / layer-wise unstructured magnitude masks and structured (filter) pruning."""

import torch
from l7core import BigCNN

PRUNABLE = ["conv1.weight", "conv2.weight", "conv3.weight", "fc1.weight", "fc2.weight"]
CONV = ["conv1", "conv2", "conv3"]


def _prunable(model):
    return {n: p.detach() for n, p in model.named_parameters() if n in PRUNABLE}


def _mask_smallest(abs_w, k):
    """0/1 mask that zeroes the k smallest-magnitude entries of abs_w."""
    if k <= 0:
        return torch.ones_like(abs_w)
    thr = torch.kthvalue(abs_w.flatten(), k).values
    return (abs_w > thr).float()


def global_masks(model, sparsity):
    """Rank ALL prunable weights together by |w| and remove the smallest sparsity fraction."""
    ps = _prunable(model)
    all_abs = torch.cat([p.abs().flatten() for p in ps.values()])
    k = int(round(sparsity * all_abs.numel()))
    if k <= 0:
        return {n: torch.ones_like(p) for n, p in ps.items()}
    thr = torch.kthvalue(all_abs, k).values
    return {n: (p.abs() > thr).float() for n, p in ps.items()}


def layerwise_masks(model, sparsity):
    """Remove the smallest sparsity fraction inside each layer separately."""
    return {
        n: _mask_smallest(p.abs(), int(round(sparsity * p.numel())))
        for n, p in _prunable(model).items()
    }


def structured_keep(model, fraction):
    """Keep filters with largest L2 norm."""
    keep = {}
    for c in CONV:
        w = getattr(model, c).weight.detach()
        out = w.shape[0]
        n_keep = max(1, out - int(round(out * fraction)))
        norms = w.reshape(out, -1).norm(dim=1)
        keep[c] = torch.sort(torch.topk(norms, n_keep).indices).values
    return keep


def structured_masks(model, keep):
    """Zero whole filters."""
    masks = {}
    for c in CONV:
        layer = getattr(model, c)
        v = torch.zeros(layer.weight.shape[0])
        v[keep[c]] = 1.0
        masks[f"{c}.weight"] = (
            v.view(-1, 1, 1, 1).expand_as(layer.weight).clone()
        )
        masks[f"{c}.bias"] = v.clone()
    return masks


def materialize(model, keep):
    """Build smaller dense model after structured pruning."""
    k1, k2, k3 = keep["conv1"], keep["conv2"], keep["conv3"]

    hidden = model.fc1.out_features
    new = BigCNN(len(k1), len(k2), len(k3), hidden)

    with torch.no_grad():
        new.conv1.weight.copy_(model.conv1.weight[k1])
        new.conv1.bias.copy_(model.conv1.bias[k1])

        new.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
        new.conv2.bias.copy_(model.conv2.bias[k2])

        new.conv3.weight.copy_(model.conv3.weight[k3][:, k2])
        new.conv3.bias.copy_(model.conv3.bias[k3])

        w = (
            model.fc1.weight
            .reshape(hidden, model.conv3.out_channels, 7, 7)[:, k3]
            .reshape(hidden, -1)
        )

        new.fc1.weight.copy_(w)
        new.fc1.bias.copy_(model.fc1.bias)

        new.fc2.weight.copy_(model.fc2.weight)
        new.fc2.bias.copy_(model.fc2.bias)

    return new.eval()


def apply_masks(model, masks):
    """Apply pruning masks in-place."""
    with torch.no_grad():
        params = dict(model.named_parameters())
        for name, mask in masks.items():
            if name in params:
                params[name].mul_(mask)


def weight_sparsity(model):
    """Fraction of exactly-zero entries."""
    ps = _prunable(model)
    per = {n: float((p == 0).float().mean()) for n, p in ps.items()}
    zeros = sum(int((p == 0).sum()) for p in ps.values())
    total = sum(p.numel() for p in ps.values())
    return zeros / total, per


def mask_intact(model, masks):
    """Check that masked entries stayed zero."""
    params = dict(model.named_parameters())
    return all(
        float((params[n].detach() * (1 - m)).abs().max()) == 0.0
        for n, m in masks.items()
    )