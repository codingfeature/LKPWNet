import time
import os
import torch
import random
import numpy as np
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from torch.optim import lr_scheduler
from tqdm import tqdm
from datasets import bladder as bladder
import utils.image_transforms as joint_transforms
import utils.transforms as extended_transforms
from utils.loss import *
from utils.metrics import diceCoeffv2
from utils import misc, helpers
from utils.pytorchtools import EarlyStopping
from utils.LRScheduler import PolyLR
# 导入所有需要的网络
from networks.u_net import UNet
from networks.TransAttUnet import UNet_Attention_Transformer_Multiscale
from networks.GA2Net import PVT_CASCADE
from networks.swintransformer import SwinTransformer
from networks.APFormer import APFormer_Model
from networks.LUCFNet import U_DCT
from networks.BATFormer import C2FTransformer
from networks.GoLTV5.GoLTransformer import GoLTransformerUNet
from networks.SwinUNet import SwinTransformerSys
from networks.segformer import SegFormer
from networks.XUNet import XUNet
from networks.EffectNet import ENet

# 超参设置
crop_size = 512
batch_size = 1
n_epoch = 200
early_stop__eps = 1e-3
early_stop_patience = 20
initial_lr = 1e-4
threshold_lr = 1e-6
weight_decay = 1e-5
optimizer_type = 'adam'
scheduler_type = 'StepLR'
label_smoothing = 0.001
aux_loss = False
gamma = 0.5
alpha = 0.85
model_number = random.randint(1, 1e6)

root_path = r'Zhou'
fold = 1
depth = 5
loss_name = 'ce'
reduction = ''

# 训练集路径
train_path = os.path.join(r'datasets/ISIC2017')
val_path = os.path.join(r'datasets/ISIC2017')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

orth_lambda = 1e-3
num_class = 2
palette = [0, 255]


def train(train_loader, val_loader, net, criterion, optimizer, scheduler, warm_scheduler,
          early_stopping, num_epoches, iters, writer, val_writer, model_name):
    """训练单个模型"""
    for epoch in range(1, num_epoches + 1):
        st = time.time()
        train_class_dices = np.array([0] * (num_class), dtype=np.float64)
        val_class_dices = np.array([0] * (num_class), dtype=np.float64)
        val_dice_arr = []
        train_losses = []
        val_losses = []
        train_dice = 0
        val_dice = 0

        net.train()
        for batch, ((input, mask), file_name) in enumerate(train_loader, 1):
            X = input.to(device)
            y = mask.to(device)
            optimizer.zero_grad()
            output = net(X)
            output = torch.sigmoid(output)
            loss_output = criterion(output, y)
            loss = loss_output
            loss.backward()
            optimizer.step()
            iters += 1
            train_losses.append(loss.item())

            class_dice = []
            for i in range(1, num_class):
                cur_dice = diceCoeffv2(output[:, i:i + 1, :], y[:, i:i + 1, :]).cpu().item()
                class_dice.append(cur_dice)
            mean_dice = sum(class_dice) / len(class_dice)
            train_dice += mean_dice
            train_class_dices += np.array(class_dice)

            string_print = 'epoch: {} - iters: {} - loss: {:.4} - meandice: {:.4} - time: {:.2}' \
                .format(epoch, iters, loss.data.cpu(), mean_dice, time.time() - st)
            misc.log(string_print)
            st = time.time()

        train_mean_dice = train_dice / len(train_loader)
        train_loss = np.average(train_losses)
        scheduler.step()
        writer.add_scalar('main_loss', train_loss, epoch)
        writer.add_scalar('main_dice', train_mean_dice, epoch)

        print('epoch {}/{} - train_loss: {:.4} - train_mean_dice: {:.4}'.format(
            epoch, num_epoches, train_loss, train_mean_dice))

        # 验证
        net.eval()
        for val_batch, ((input, mask), file_name) in tqdm(enumerate(val_loader, 1)):
            val_X = input.to(device)
            val_y = mask.to(device)
            pred = net(val_X)
            pred = torch.sigmoid(pred)
            val_loss = criterion(pred, val_y)
            val_losses.append(val_loss.item())
            pred = pred.cpu().detach()
            val_class_dice = []
            for i in range(1, num_class):
                val_class_dice.append(diceCoeffv2(pred[:, i:i + 1, :], mask[:, i:i + 1, :]))
            mean_dice_val = sum(val_class_dice) / len(val_class_dice)
            val_dice += mean_dice_val

        val_mean_dice = val_dice / len(val_loader)
        val_loss = np.average(val_losses)

        val_writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
        val_writer.add_scalar('main_loss', val_loss, epoch)
        val_writer.add_scalar('main_dice', val_mean_dice, epoch)

        if epoch == 1:
            print('val_loss: {:.4} - val_mean_dice: {:.4}'.format(val_loss, val_mean_dice))
        else:
            print('val_loss: {:.4} - val_mean_dice: {:.4} - best score: {:.4}'.format(
                val_loss, val_mean_dice, early_stopping.best_score))
        print('lr: {}'.format(optimizer.param_groups[0]['lr']))

        early_stopping(val_mean_dice, net, epoch)
        if early_stopping.early_stop:
            print("Early stopping")
            break

    print('----------------------------------------------------------')
    print('save epoch {}'.format(early_stopping.save_epoch))
    print('stoped epoch {}'.format(epoch))
    print('----------------------------------------------------------')


def main():
    # ========== 定义要训练的模型列表 ==========
    # 格式：(模型名称, 模型构建函数)
    model_configs = [
        ("GA2Net", lambda: PVT_CASCADE(3, 2).to(device)),
        ("UNet", lambda: XUNet(3, 2).to(device)),
        ("TransAttUNet", lambda: UNet_Attention_Transformer_Multiscale(3, 2).to(device)),
        # 可继续添加其他模型，例如：
        # ("C2FTransformer", lambda: C2FTransformer().cuda()),
        # ("SwinTransformer", lambda: SwinTransformer(img_size=512, num_classes=2).to(device)),
    ]

    # ========== 数据预处理（所有模型共用） ==========
    center_crop = joint_transforms.CenterCrop(crop_size)
    input_transform = extended_transforms.NpyToTensor()
    target_transform = extended_transforms.MaskToTensor()

    train_set = bladder.Dataset(train_path, 'train', fold, joint_transform=None, center_crop=center_crop,
                                transform=input_transform, target_transform=target_transform,
                                num_class=num_class, palette=palette)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)

    val_set = bladder.Dataset(val_path, 'val', fold, joint_transform=None, transform=input_transform,
                              center_crop=center_crop, target_transform=target_transform,
                              num_class=num_class, palette=palette)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    criterion = nn.BCELoss()  # 注意：确保你的mask是one-hot格式，否则需改用CrossEntropyLoss

    # ========== 依次训练每个模型 ==========
    for model_name, model_builder in model_configs:
        print(f"\n{'='*60}\n开始训练模型: {model_name}\n{'='*60}")

        # 为每个模型创建独立的日志和早停路径
        current_model_name = f"{model_name}_depth={depth}_fold={fold}_{loss_name}"
        writer = SummaryWriter(os.path.join(root_path, 'log/train', current_model_name))
        val_writer = SummaryWriter(os.path.join(root_path, 'log/val', current_model_name))
        early_stopping = EarlyStopping(early_stop_patience, verbose=True, delta=early_stop__eps,
                                       path=os.path.join(root_path, 'checkpoint', f'{current_model_name}.pth'))

        net = model_builder()

        # 优化器
        if optimizer_type == 'adam':
            optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr, weight_decay=weight_decay)
        else:
            optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)

        # 学习率调度器
        if scheduler_type == 'StepLR':
            scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
        elif scheduler_type == 'ReduceLR':
            scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
        elif scheduler_type == 'poly':
            scheduler = PolyLR(optimizer, max_iter=n_epoch, power=0.9)
        else:
            scheduler = None

        # 开始训练
        train(train_loader, val_loader, net, criterion, optimizer, scheduler, None,
              early_stopping, n_epoch, 0, writer, val_writer, current_model_name)

        # 清理显存，避免下一模型 OOM
        del net, optimizer, scheduler, writer, val_writer
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()