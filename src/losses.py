"""Segmentation loss functions (Dice, IoU/Jaccard, BCE combinations, and deep supervision)."""

import warnings

import torch
import torch.nn as nn


def _get_activation(activation):
    if activation is None or activation == "none":
        return lambda x: x
    if activation == "sigmoid":
        return torch.nn.Sigmoid()
    if activation == "softmax2d":
        return torch.nn.Softmax2d()
    raise NotImplementedError("Activation implemented for sigmoid and softmax2d")


def f_score(pr, gt, beta=1, eps=1e-7, threshold=None, activation="sigmoid"):
    """Compute F-beta (Dice when beta=1) score between prediction and ground truth."""
    activation_fn = _get_activation(activation)
    pr = activation_fn(pr)

    if threshold is not None:
        pr = (pr > threshold).float()

    tp = torch.sum(gt * pr)
    fp = torch.sum(pr) - tp
    fn = torch.sum(gt) - tp

    score = ((1 + beta**2) * tp + eps) / (
        (1 + beta**2) * tp + beta**2 * fn + fp + eps
    )
    return score


def iou_score(pr, gt, eps=1e-7, threshold=None, activation="sigmoid"):
    """Compute soft/hard IoU (Jaccard index): intersection / union."""
    activation_fn = _get_activation(activation)
    pr = activation_fn(pr)

    if threshold is not None:
        pr = (pr > threshold).float()

    intersection = torch.sum(gt * pr)
    union = torch.sum(gt) + torch.sum(pr) - intersection
    return (intersection + eps) / (union + eps)


class DiceLoss(nn.Module):
    __name__ = "dice_loss"

    def __init__(self, eps=1e-7, activation="sigmoid"):
        super().__init__()
        self.activation = activation
        self.eps = eps

    def forward(self, y_pr, y_gt):
        return 1 - f_score(
            y_pr,
            y_gt,
            beta=1,
            eps=self.eps,
            threshold=None,
            activation=self.activation,
        )


class BCEDiceLoss(DiceLoss):
    __name__ = "bce_dice_loss"

    def __init__(self, eps=1e-7, activation="sigmoid", lambda_dice=1.0, lambda_bce=1.0):
        super().__init__(eps, activation)
        if activation is None or activation == "none":
            self.bce = nn.BCELoss(reduction="mean")
        else:
            self.bce = nn.BCEWithLogitsLoss(reduction="mean")
        self.lambda_dice = lambda_dice
        self.lambda_bce = lambda_bce

    def forward(self, y_pr, y_gt):
        dice = super().forward(y_pr, y_gt)
        bce = self.bce(y_pr, y_gt)
        return (self.lambda_dice * dice) + (self.lambda_bce * bce)


class IoULoss(nn.Module):
    __name__ = "iou_loss"

    def __init__(self, eps=1e-7, activation="sigmoid"):
        super().__init__()
        self.activation = activation
        self.eps = eps

    def forward(self, y_pr, y_gt):
        return 1 - iou_score(
            y_pr,
            y_gt,
            eps=self.eps,
            threshold=None,
            activation=self.activation,
        )


class BCEIoULoss(IoULoss):
    __name__ = "bce_iou_loss"

    def __init__(self, eps=1e-7, activation="sigmoid", lambda_iou=1.0, lambda_bce=1.0):
        super().__init__(eps, activation)
        if activation is None or activation == "none":
            self.bce = nn.BCELoss(reduction="mean")
        else:
            self.bce = nn.BCEWithLogitsLoss(reduction="mean")
        self.lambda_iou = lambda_iou
        self.lambda_bce = lambda_bce

    def forward(self, y_pr, y_gt):
        iou = super().forward(y_pr, y_gt)
        bce = self.bce(y_pr, y_gt)
        return (self.lambda_iou * iou) + (self.lambda_bce * bce)


def deep_supervision_loss(preds, target, loss_fn, weights=None):
    """Compute weighted deep-supervision loss across multi-scale predictions."""
    if weights is None:
        weights = [1.0] * len(preds)
    assert len(preds) == len(weights)

    loss = 0.0
    updated_weights = list(weights)
    for i in range(len(preds)):
        loss = loss + updated_weights[i] * loss_fn(preds[i], target)
        updated_weights[i] = 1.0 / (loss.item() + 1e-8)
    return loss, updated_weights


def compute_iou(pred_mask, gt_mask, eps=1e-7):
    """Compute binary IoU for PyTorch boolean/binary tensors."""
    pred = pred_mask > 0.5
    gt = gt_mask > 0.5
    intersection = torch.logical_and(gt, pred).sum().float()
    union = torch.logical_or(gt, pred).sum().float()
    return ((intersection + eps) / (union + eps)).item()


class DiceLossUNet(nn.Module):
    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_pred.size() == y_true.size()
        y_pred = torch.sigmoid(y_pred[:, 0].contiguous().view(-1).float())
        y_true = y_true[:, 0].contiguous().view(-1).float()
        intersection = (y_pred * y_true).sum()
        dsc = (2.0 * intersection + self.smooth) / (
            y_pred.sum() + y_true.sum() + self.smooth
        )
        if torch.isnan(dsc) or torch.isinf(dsc):
            warnings.warn("NaN or Inf encountered in DiceLossUNet", RuntimeWarning)
        return 1.0 - dsc


class CombinedLoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_bce=0.5):
        super().__init__()
        self.dice_loss = DiceLossUNet()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce

    def forward(self, y_pred, y_true):
        dice_loss = self.dice_loss(y_pred, y_true)
        bce_loss = self.bce_loss(y_pred, y_true)
        return self.weight_dice * dice_loss + self.weight_bce * bce_loss
