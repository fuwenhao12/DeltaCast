"""Loss functions and penalty terms for Stage-1 and head training.
Inputs: model predictions and target tensors.
Outputs: scalar loss terms."""
import torch
import torch.nn.functional as F

def variant_loss(pred, tgt_inc, ext, pos_weight=None):
    continuous = F.smooth_l1_loss(pred['increment'], tgt_inc)
    gx = F.l1_loss(torch.diff(pred['increment'], dim=-1), torch.diff(tgt_inc, dim=-1))
    gy = F.l1_loss(torch.diff(pred['increment'], dim=-2), torch.diff(tgt_inc, dim=-2))
    if pos_weight is not None:
        extreme = F.binary_cross_entropy_with_logits(pred['extreme_logits'], ext, pos_weight=torch.tensor(pos_weight, device=ext.device))
    else:
        extreme = F.binary_cross_entropy_with_logits(pred['extreme_logits'], ext)
    sigma = pred['log_sigma'].exp()
    nll = torch.mean(0.5 * ((pred['increment'] - tgt_inc) / sigma) ** 2 + pred['log_sigma'])
    return continuous + 0.1 * (gx + gy) + 0.5 * extreme + 0.05 * nll
