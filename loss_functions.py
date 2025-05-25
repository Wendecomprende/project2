from pickletools import uint1
import torch
import json
import torch.nn as nn

def f_score(pr, gt, beta=1, eps=1e-7, threshold=None, activation='sigmoid'):
    """
    Args:
        pr (torch.Tensor): A list of predicted elements
        gt (torch.Tensor): A list of elements that are to be predicted
        eps (float): epsilon to avoid zero division
        threshold: threshold for outputs binarization
    Returns:
        float: IoU (Jaccard) score
    """

    if activation is None or activation == "none":
        activation_fn = lambda x: x
    elif activation == "sigmoid":
        activation_fn = torch.nn.Sigmoid()
    elif activation == "softmax2d":
        activation_fn = torch.nn.Softmax2d()
    else:
        raise NotImplementedError(
            "Activation implemented for sigmoid and softmax2d"
        )

    pr = activation_fn(pr)

    if threshold is not None:
        pr = (pr > threshold).float()


    tp = torch.sum(gt * pr)
    fp = torch.sum(pr) - tp
    fn = torch.sum(gt) - tp

    score = ((1 + beta ** 2) * tp + eps) \
            / ((1 + beta ** 2) * tp + beta ** 2 * fn + fp + eps)

    return score

class DiceLoss(nn.Module):
    __name__ = 'dice_loss'

    def __init__(self, eps=1e-7, activation='sigmoid'):
        super().__init__()
        self.activation = activation
        self.eps = eps

    def forward(self, y_pr, y_gt):
        return 1 - f_score(y_pr, y_gt, beta=1, 
                           eps=self.eps, threshold=None, 
                           activation=self.activation)

class BCEDiceLoss(DiceLoss):
    __name__ = 'bce_dice_loss'

    def __init__(self, eps=1e-7, activation='sigmoid', lambda_dice=1.0, lambda_bce=1.0):
        super().__init__(eps, activation)
        if activation == None:
            self.bce = nn.BCELoss(reduction='mean')
        else:
            self.bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.lambda_dice=lambda_dice
        self.lambda_bce=lambda_bce

    def forward(self, y_pr, y_gt):
        dice = super().forward(y_pr, y_gt)
        bce = self.bce(y_pr, y_gt)
        return (self.lambda_dice*dice) + (self.lambda_bce* bce)

class IoULoss(DiceLoss):
    __name__ = 'iou_loss'

    def __init__(self, eps=1e-7, activation='sigmoid'):
        super().__init__(eps, activation)

    def forward(self, y_pr, y_gt):
        return 1 - f_score(y_pr, y_gt, beta=1, 
                           eps=self.eps, threshold=None, 
                           activation=self.activation)
    
class BCEIoULoss(IoULoss):
    __name__ = 'bce_iou_loss'

    def __init__(self, eps=1e-7, activation='sigmoid', lambda_iou=1.0, lambda_bce=1.0):
        super().__init__(eps, activation)
        if activation == None:
            self.bce = nn.BCELoss(reduction='mean')
        else:
            self.bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.lambda_iou=lambda_iou
        self.lambda_bce=lambda_bce

    def forward(self, y_pr, y_gt):
        iou = super().forward(y_pr, y_gt)
        bce = self.bce(y_pr, y_gt)
        return (self.lambda_iou*iou) + (self.lambda_bce* bce)
    
def deep_supervision_loss(preds, target, loss_fn, weights=None):
    # preds is a tuple of predictions (d1, d2, d3, d4, d5)
    if weights is None:
        weights = [1, 1, 1, 1, 1]  # Equal weights if not specified
    assert len(preds) == len(weights)
    
    loss = 0
    for i in range(len(preds)):
        loss += weights[i] * loss_fn(preds[i], target)
        weights[i] = 1 / (loss.item() + 1e-8)
    return loss, weights

def compute_iou(pred_mask, gt_mask):
    intersection = torch.logical_and(gt_mask, pred_mask).sum()
    union = torch.logical_or(gt_mask, pred_mask).sum()
    return intersection.item() / union.item()

import torch.nn as nn


class DiceLossUNet(nn.Module):

    def __init__(self, smooth: float = 1.0) -> None:
        super(DiceLossUNet, self).__init__()
        self.smooth = smooth

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_pred.size() == y_true.size()
        y_pred = y_pred[:, 0].contiguous().view(-1).float()
        y_true = y_true[:, 0].contiguous().view(-1).float()
        intersection = (y_pred * y_true).sum()
        dsc = (2. * intersection + self.smooth) / (
            y_pred.sum() + y_true.sum() + self.smooth
        )
        
        if torch.isnan(dsc) or torch.isinf(dsc):
            problematic_tensors = {
                'y_pred': y_pred.tolist(),
                'y_true': y_true.tolist()
            }
            with open('problematic_tensors.json', 'w') as f:
                json.dump(problematic_tensors, f)
            print('Problematic tensors saved to problematic_tensors.json')

        return 1. - dsc

class CombinedLoss(nn.Module):
    def __init__(self, weight_dice=0.5, weight_bce=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLossUNet()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce

    def forward(self, y_pred, y_true):
        dice_loss = self.dice_loss(y_pred, y_true)
        bce_loss = self.bce_loss(y_pred, y_true)
        combined_loss = self.weight_dice * dice_loss + self.weight_bce * bce_loss
        return combined_loss
