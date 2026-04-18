import torch.nn.functional as F
from torch.nn.modules.loss import _Loss
from utils.metrics import *


class BinarySoftDiceLoss(_Loss):

    def __init__(self):
        super(BinarySoftDiceLoss, self).__init__()

    def forward(self, y_pred, y_true):
        mean_dice = diceCoeffv2(y_pred, y_true)
        return 1 - mean_dice


class DiceLoss(nn.Module):

    def __init__(self, alpha=0.5, beta=0.5, size_average=True, reduce=True):
        super(DiceLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta

        self.size_average = size_average
        self.reduce = reduce

    def forward(self, preds, targets):
        N = preds.size[:,0,:,:]
        C = preds.size[:,1,:,:]

        P = F.softmax(preds, dim=1)
        smooth = torch.zeros(C, dtype=torch.float32).fill_(0.00001)

        class_mask = torch.zeros(preds.shape).to(preds.device)
        class_mask.scatter_(1, targets, 1.)

        ones = torch.ones(preds.shape).to(preds.device)
        P_ = ones - P
        class_mask_ = ones - class_mask

        TP = P * class_mask
        FP = P * class_mask_
        FN = P_ * class_mask

        smooth = smooth.to(preds.device)
        self.alpha = FP.transpose(0, 1).reshape(C, -1).sum(dim=(1)) / ((FP.transpose(0, 1).reshape(C, -1).sum(
            dim=(1)) + FN.transpose(0, 1).reshape(C, -1).sum(dim=(1))) + smooth)

        self.alpha = torch.clamp(self.alpha, min=0.2, max=0.8)
        # print('alpha:', self.alpha)
        self.beta = 1 - self.alpha
        num = torch.sum(TP.transpose(0, 1).reshape(C, -1), dim=(1)).float()
        den = num + self.alpha * torch.sum(FP.transpose(0, 1).reshape(C, -1), dim=(1)).float() + self.beta * torch.sum(
            FN.transpose(0, 1).reshape(C, -1), dim=(1)).float()

        dice = num / (den + smooth)

        if not self.reduce:
            loss = torch.ones(C).to(dice.device) - dice
            return loss

        loss = 1 - dice
        loss = loss.sum()

        if self.size_average:
            loss /= C

        return loss

class SoftDiceLoss(_Loss):

    def __init__(self, num_classes):
        super(SoftDiceLoss, self).__init__()
        self.num_classes = num_classes

    def forward(self, y_pred, y_true):
        class_dice = []
        # 从1开始排除背景，前提是颜色表palette中背景放在第一个位置 [[0], ..., ...]
        for i in range(1, self.num_classes):
            class_dice.append(diceCoeffv2(y_pred[:, i:i + 1, :, :], y_true[:, i:i + 1, :, :]))
        mean_dice = sum(class_dice) / len(class_dice)
        return 1 - mean_dice


class SoftDiceLossV2(_Loss):
    def __init__(self, num_classes, weight=[0.73, 0.73, 0.69, 0.93, 0.92], reduction="sum"):
        super(SoftDiceLossV2, self).__init__()
        self.num_classes = num_classes
        self.reduction = reduction
        self.weight = weight

    def forward(self, y_pred, y_true):
        class_loss = []
        for i in range(1, self.num_classes):
            dice = diceCoeffv2(y_pred[:, i:i + 1, :], y_true[:, i:i + 1, :])
            class_loss.append((1-dice) * self.weight[i-1])
        if self.reduction == 'mean':
            return sum(class_loss) / len(class_loss)
        elif self.reduction == 'sum':
            return sum(class_loss)
        else:
            raise NotImplementedError("no such reduction.")


class BinaryTverskyLoss(_Loss):
    def __init__(self, alpha=0.7):
        super(BinaryTverskyLoss, self).__init__()
        self.alpha = alpha

    def forward(self, y_pred, y_true):

        mean_tl = tversky(y_pred, y_true, alpha=self.alpha)
        return 1 - mean_tl


class TverskyLoss(_Loss):
    def __init__(self, num_classes, alpha=0.7):
        super(TverskyLoss, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha

    def forward(self, y_pred, y_true):
        tis = []
        for i in range(1, self.num_classes):
            tis.append(tversky(y_pred[:, i:i + 1, :], y_true[:, i:i + 1, :], alpha=self.alpha))
        ti = sum(tis) / len(tis)
        return 1 - ti


class TverskyLossV2(_Loss):
    def __init__(self, num_classes, alpha=0.7, weight=[0.73, 0.73, 0.69, 0.93, 0.92], reduction="sum"):
        super(TverskyLossV2, self).__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.reduction = reduction
        self.weight = weight

    def forward(self, y_pred, y_true):
        tls = []
        for i in range(1, self.num_classes):
            dice = tversky(y_pred[:, i:i + 1, :], y_true[:, i:i + 1, :], alpha=self.alpha)
            tls.append((1 - dice) * self.weight[i-1])
        if self.reduction == 'sum':
            return sum(tls)
        elif self.reduction == 'mean':
            return sum(tls) / len(tls)
        else:
            raise NotImplementedError("no such reduction.")

class BinaryTverskyLoss(_Loss):
    def __init__(self, alpha=0.7):
        super(BinaryTverskyLoss, self).__init__()
        self.alpha = alpha

    def forward(self, y_pred, y_true):

        ti = tversky(y_pred, y_true, alpha=self.alpha)
        return 1 - ti


class FocalTverskyLoss(_Loss):
    def __init__(self, num_classes, gamma=0.75, alpha=0.7):
        super(FocalTverskyLoss, self).__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, y_pred, y_true):
        tis = []
        for i in range(1, self.num_classes):
            tis.append(tversky(y_pred[:, i:i + 1, :], y_true[:, i:i + 1, :], alpha=self.alpha))
        ti = sum(tis) / len(tis)
        return torch.pow((1 - ti), self.gamma)

class BCELOSSes(_Loss):

    def __init__(self):
        super(BCELOSSes, self).__init__()

    def forward(self, y_pred, y_true):
        crit = nn.BCELoss()
        bce = crit(y_pred, y_true)
        return bce




class WBCELoss(_Loss):
    def __init__(self, num_classes,  smooth=0, size=None, weight=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0), reduction='mean', ignore_index=255):
        super(WBCELoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.weights = None
        if weight:
            weights = []
            w = torch.ones([1, size, size])
            for v in weight:
                weights.append(w * v)
            self.weights = torch.cat(weights, dim=0)
        self.bce_loss = nn.BCELoss(self.weights, reduction, ignore_index)

    def forward(self, inputs, targets):

        # return self.bce_loss(inputs, targets * (1 - self.smooth) + self.smooth / self.num_classes)
        return self.bce_loss(inputs, (1 - self.smooth) + self.smooth / self.num_classes)


class BCE_Dice_Loss(_Loss):
    def __init__(self, num_classes, smooth=0, weight=[1.0, 1.0]):
        super(BCE_Dice_Loss, self).__init__()
        self.bce_loss = nn.BCELoss()
        self.dice_loss = SoftDiceLoss(num_classes=num_classes)
        self.weight = weight
        self.smooth = smooth
        self.num_classes = num_classes

    def forward(self, inputs, targets):
        return self.weight[0] * self.bce_loss(inputs, targets * (1 - self.smooth) + self.smooth / self.num_classes) + self.weight[1] * self.dice_loss(inputs, targets)


class WBCE_Dice_Loss(_Loss):
    def __init__(self, num_classes, smooth=0, size=None, weight=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)):
        super(WBCE_Dice_Loss, self).__init__()
        self.wbce_loss = WBCELoss(num_classes=num_classes, smooth=smooth, size=size, weight=weight)
        self.dice_loss = SoftDiceLoss(num_classes=num_classes)

    def forward(self, inputs, targets):
        return self.wbce_loss(inputs, targets) + self.dice_loss(inputs, targets)















