"""Loss functions used for training MPADMM-Net.

* Segmentation loss at the final output:
    - Cross-entropy between predicted simplex membership v_K and one-hot GT.
* Deep supervision: per-layer CE on intermediate v_k (encourages the early
  iterates to already be useful, like LISTA / ADMM-Net).
* Optional TV penalty on the final membership (acts as a stabiliser, but is
  weighted by 0 by default since the network layers already perform TV-style
  soft-thresholding).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import grad


class DeeplySupervisedCELoss(nn.Module):
    def __init__(self, intermediate_weight=0.3, tv_weight=0.0):
        super().__init__()
        self.intermediate_weight = intermediate_weight
        self.tv_weight = tv_weight

    def forward(self, seg_prob, intermediates, label, mask=None, ds_w=None):
        """
        Args:
            seg_prob:     [B, N, H, W] final simplex membership
            intermediates: list of dicts with 'v' from every stage
            label:        [B, N, H, W] one-hot ground truth
            mask:         [B, 1, H, W] optional mask
            ds_w:         optional [K] tensor of softmax-normalised deep-supervision
                          weights returned by MPADMMNet.  When provided, the
                          hand-crafted geometric decay is replaced with these
                          learned weights; this lets the optimisation assign
                          supervision to whichever stages are most useful.
        """
        log_p = torch.log(seg_prob.clamp_min(1e-8))
        ce = -(label * log_p).sum(1)
        if mask is not None:
            ce = ce * mask[:, 0]
            n = mask[:, 0].sum().clamp_min(1.0)
            loss_final = (ce).sum() / n / seg_prob.shape[1]
        else:
            loss_final = ce.mean()

        # deep supervision
        loss_deep = 0.0
        if self.intermediate_weight > 0 and len(intermediates) > 0:
            K = len(intermediates)
            if ds_w is None:
                w_decay = 0.5 ** (K - 1)  # geometric-decay fallback
                weights = [w_decay ** (K - 1 - i) for i in range(K)]
                wsum = sum(weights)
                weights = [w / wsum for w in weights]
            else:
                # caller-supplied per-stage weights, already normalised
                weights = [float(ds_w[i].detach()) for i in range(K)]
            for w_i, d in zip(weights, intermediates):
                v = d["v"]
                log_pk = torch.log(v.clamp_min(1e-8))
                ce_k = -(label * log_pk).sum(1)
                if mask is not None:
                    ce_k = ce_k * mask[:, 0]
                    loss_deep = loss_deep + w_i * (ce_k.sum() / n / v.shape[1])
                else:
                    loss_deep = loss_deep + w_i * ce_k.mean()

        # optional total-variation regulariser on the final membership
        loss_tv = 0.0
        if self.tv_weight > 0:
            g = grad(seg_prob)                # [B,N,2,H,W]
            gn = g.pow(2).sum(2).add(1e-8).sqrt()
            if mask is not None:
                gn = gn * mask
                loss_tv = gn.sum() / (mask.sum() * seg_prob.shape[1] + 1e-8)
            else:
                loss_tv = gn.mean()

        total = loss_final + self.intermediate_weight * loss_deep + self.tv_weight * loss_tv
        return total, {
            "ce_final": loss_final.detach(),
            "ce_deep": loss_deep.detach() if isinstance(loss_deep, torch.Tensor) else loss_deep,
            "tv": loss_tv.detach() if isinstance(loss_tv, torch.Tensor) else loss_tv,
        }


def dice_score(pred, label, mask=None, eps=1e-8):
    """Per-phase Dice score.

    Args:
        pred, label: [B, N, H, W] (probabilities for pred; one-hot for label).
        mask: [B,1,H,W]
    Returns:
        dice: [N] averaged Dice over the batch.
    """
    pred_bin = pred.argmax(dim=1, keepdim=True)  # [B,1,H,W]
    pred_oh = torch.zeros_like(pred).scatter_(1, pred_bin, 1.0)
    inter = (pred_oh * label)
    union = (pred_oh + label)
    if mask is not None:
        inter = inter * mask
        union = union * mask
        dims = (0, 2, 3)
        # normalise by mask pixels per phase
        inter_s = inter.sum(dim=dims)
        union_s = union.sum(dim=dims).clamp_min(eps)
    else:
        inter_s = inter.sum(dim=(0, 2, 3))
        union_s = union.sum(dim=(0, 2, 3)).clamp_min(eps)
    dice = (2 * inter_s) / union_s
    return dice
