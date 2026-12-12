"""Physics consistency losses for the original U-Net. Only used during training."""
import torch
from torch.nn import functional as F
from unet_model import UNetPotential


def physics_inputs(x):
    """Split the two charges without changing their positions or permittivity."""
    q, eps = x[:, :1], x[:, 1:]
    flat = q.flatten(1)
    first = flat.abs().argmax(dim=1, keepdim=True)
    q1 = torch.zeros_like(flat).scatter(1, first, flat.gather(1, first)).view_as(q)
    q2 = q - q1
    # All legal charge levels are even, from -20 to 20 inclusive.
    double = flat.abs().amax(dim=1) <= 10
    half = (flat.remainder(4) == 0).all(dim=1)
    alpha = torch.where(double, 2., torch.where(half, 0.5, -1.)).view(-1, 1, 1, 1)
    def pair(charge):
        return torch.cat((charge, eps), dim=1)
    return pair(alpha*q), pair(q1), pair(q2), alpha


def physics_loss(model, x, y, lambda_scale=0.1, lambda_super=0.1):
    scaled, first, second, alpha = physics_inputs(x)
    pred, scaled_pred, v1, v2 = model(torch.cat((x, scaled, first, second))).chunk(4)
    assert pred.shape == y.shape
    voltage = F.mse_loss(pred, y)
    scale = F.mse_loss(scaled_pred, alpha * pred)
    superposition = F.mse_loss(pred, v1 + v2)
    total = voltage + lambda_scale * scale + lambda_super * superposition
    return total, voltage, scale, superposition
