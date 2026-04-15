import os
from scipy.stats import poisson
from skimage.transform import rescale, resize
import numpy as np

import torch
import torch.nn as nn

def save(ckpt_dir, net, optim, epoch):
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)

    torch.save({'net': net.state_dict(), 'optim': optim.state_dict()},
               "%s/model_epoch%d.pth" % (ckpt_dir, epoch))


def compute_pos_weight(dataset, max_samples=None):
    pos = 0
    neg = 0

    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    for i in range(n):
        y = dataset[i]['label']
        # label 값이 0/255일 수도 있으니 이진화 기준을 둠
        y = (y > 0.5).to(torch.uint8)

        pos += int((y == 1).sum().item())
        neg += int((y == 0).sum().item())

    if pos == 0:
        raise ValueError("Positive pixel count is zero. (라벨이 전부 0인지 확인 필요)")

    return neg / pos

# def load(ckpt_dir, net, optim):
#     if not os.path.exists(ckpt_dir):
#         epoch = 0
#         return net, optim, epoch
#
#     ckpt_lst = os.listdir(ckpt_dir)
#     ckpt_lst.sort(key=lambda  f: int(''.join(filter(str.isdigit, f))))
#
#     dict_model = torch.load('%s/%s' % (ckpt_dir, ckpt_lst[-1]))
#
#     net.load_state_dict(dict_model['net'])
#     optim.load_state_dict(dict_model['optim'])
#     epoch = int(ckpt_lst[-1].split('epoch')[1].split('.pth')[0])
#     # print(int(ckpt_lst[-1].split('epoch')[1].split('.pth')[0]))
#     return net, optim, epoch

def load(ckpt_dir, net, optim, index=None):
    if not os.path.exists(ckpt_dir):
        epoch = 0
        return net, optim, epoch

    ckpt_lst = os.listdir(ckpt_dir)
    ckpt_lst.sort(key=lambda  f: int(''.join(filter(str.isdigit, f))))
    if index is None:
        dict_model = torch.load('%s/%s' % (ckpt_dir, ckpt_lst[-1]))
        print(ckpt_lst[-1])
    else:

        dict_model = torch.load('%s/%s' % (ckpt_dir, ckpt_lst[index]))
        # print(ckpt_lst[index])

    net.load_state_dict(dict_model['net'])
    optim.load_state_dict(dict_model['optim'])
    epoch = int(ckpt_lst[-1].split('epoch')[1].split('.pth')[0])
    # print(epoch)
    # print(int(ckpt_lst[-1].split('epoch')[1].split('.pth')[0]))
    return net, optim, epoch


class BCEDiceLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super().__init__()

    def forward(self, input, target):
        pred = input.view(-1)
        truth = target.view(-1)

        # BCE loss
        bce_loss = nn.BCELoss()(pred, truth).double()

        # Dice Loss
        dice_coef = (2.0 * (pred * truth).double().sum() + 1) / (
            pred.double().sum() + truth.double().sum() + 1
        )

        return bce_loss + (1 - dice_coef)
