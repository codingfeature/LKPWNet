import time
import os
import torch
import random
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
# from networks.GoLTV3.UNetWithClusterTrans import UNetOriginalWithTransformer
from networks.GoLTV5.GoLTransformer import GoLTransformerUNet
from networks.BATFormer import C2FTransformer
from networks.u_net import UNet
from networks.swintransformer import SwinTransformer
from networks.APFormer import APFormer_Model
from networks.LUCFNet import U_DCT
from networks.BATFormer import C2FTransformer
from networks.GoLTV5.GoLTransformer import GoLTransformerUNet
from networks.swintransformer import SwinTransformer
from networks.SwinUNet import SwinTransformerSys
from networks.segformer import SegFormer
from networks.TransAttUnet import UNet_Attention_Transformer_Multiscale
from networks.XUNet import XUNet
from networks.GA2Net import PVT_CASCADE
from networks.EffectNet import ENet

# 超参设置
crop_size = 512  # 输入裁剪大小
batch_size = 1  # batch size
n_epoch = 200  # 训练的最大epoch
early_stop__eps = 1e-3  # 早停的指标阈值
early_stop_patience = 20  # 早停的epoch阈值
initial_lr = 1e-4  # 初始学习率
threshold_lr = 1e-6  # 早停的学习率阈值
weight_decay = 1e-5  # 学习率衰减率
optimizer_type = 'adam'  # adam, sgd
scheduler_type = 'StepLR'  # ReduceLR, StepLR, poly
label_smoothing = 0.001
aux_loss = False
gamma = 0.5
alpha = 0.85
model_number = random.randint(1, 1e6)

model_type = "GA2NetOnISIC"

root_path = r'Zhou'
fold = 1  # 训练集k-fold, 可设置1, 2, 3, 4, 5
depth = 5  # unet编码器的卷积层数
loss_name = 'ce'  # dice, bce, wbce, dual, wdual 多分类用dice
reduction = ''  # aug
model_name = '{}_depth={}_fold_{}_{}'.format(model_type, depth, fold, loss_name)

# 训练日志
writer = SummaryWriter(os.path.join(root_path, 'log/train', model_name))
val_writer = SummaryWriter(os.path.join(root_path, 'log/val', model_name))

# 训练集路径
train_path = os.path.join(r'datasets/ISIC2017')
val_path = os.path.join(r'datasets/ISIC2017')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Orthogonal loss 权重（可调）
orth_lambda = 1e-3  # 若 ortho_loss 很大，尝试 1e-4 或更小
num_class = 2
palette = [0, 255]  # helpers.generate_palette(2,'gray')


def main():
    # 定义网络

    net = PVT_CASCADE(3, 2).to(device)
    # net =C2FTransformer().cuda()
    # net.load_state_dict(torch.load(r"Zhou/checkpoint/UNetWithCascadedFullAttTransOnISIC2017_depth=5_fold_1_bce.pth"), strict=False)
    # 数据预处理
    center_crop = joint_transforms.CenterCrop(crop_size)
    input_transform = extended_transforms.NpyToTensor()
    target_transform = extended_transforms.MaskToTensor()

    # 训练集加载
    train_set = bladder.Dataset(train_path, 'train', fold, joint_transform=None, center_crop=center_crop,
                                transform=input_transform, target_transform=target_transform, num_class=num_class,
                                palette=palette)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    # 验证集加载
    val_set = bladder.Dataset(val_path, 'val', fold, joint_transform=None, transform=input_transform,
                              center_crop=center_crop,
                              target_transform=target_transform, num_class=num_class, palette=palette)
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False)

    criterion = nn.BCELoss()
    # 定义早停机制
    early_stopping = EarlyStopping(early_stop_patience, verbose=True, delta=early_stop__eps,
                                   path=os.path.join(root_path, 'checkpoint', '{}.pth'.format(model_name)))

    # 定义优化器
    if optimizer_type == 'adam':
        optimizer = torch.optim.Adam(net.parameters(), lr=initial_lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.9)

    # 定义学习率衰减策略
    if scheduler_type == 'StepLR':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    elif scheduler_type == 'ReduceLR':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    elif scheduler_type == 'poly':
        scheduler = PolyLR(optimizer, max_iter=n_epoch, power=0.9)
    else:
        scheduler = None

    train(train_loader, val_loader, net, criterion, optimizer, scheduler, None, early_stopping, n_epoch, 0)


def train(train_loader, val_loader, net, criterion, optimizer, scheduler, warm_scheduler, early_stopping, num_epoches,
          iters):
    for epoch in range(1, num_epoches + 1):
        st = time.time()
        train_class_dices = np.array([0] * (num_class), dtype=np.float64)
        val_class_dices = np.array([0] * (num_class), dtype=np.float64)
        val_dice_arr = []
        train_losses = []
        val_losses = []
        train_dice = 0
        val_dice = 0
        # 训练模型
        net.train()
        for batch, ((input, mask), file_name) in enumerate(train_loader, 1):
            X = input.to(device)
            y = mask.to(device)
            optimizer.zero_grad()
            output = net(X)
            output = torch.sigmoid(output)
            loss_output = criterion(output, y)
            loss = loss_output  # + orth_lambda*ortho_loss.mean()
            loss.backward()
            optimizer.step()
            iters = iters + 1
            train_losses.append(loss.item())
            class_dice = []
            for i in range(1, num_class):
                cur_dice = diceCoeffv2(output[:, i:i + 1, :], y[:, i:i + 1, :]).cpu().item()
                class_dice.append(cur_dice)
            mean_dice = sum(class_dice) / len(class_dice)
            train_dice = train_dice + mean_dice
            train_class_dices = train_class_dices + np.array(class_dice)

            string_print = 'epoch: {} - iters: {} - loss: {:.4} - meandice: {:.4} - time: {:.2}' \
                .format(epoch, iters, loss.data.cpu(), mean_dice, time.time() - st)
            misc.log(string_print)
            st = time.time()
        train_mean_dice = train_dice / (len(train_loader))
        train_loss = np.average(train_losses)
        # train_class_dices = train_class_dices / batch
        # train_mean_dice = train_class_dices.sum() / train_class_dices.size
        scheduler.step()
        writer.add_scalar('main_loss', train_loss, epoch)
        writer.add_scalar('main_dice', train_mean_dice, epoch)

        print(
            'epoch {}/{} - train_loss: {:.4} - train_mean_dice: {:.4}'.format(
                epoch, num_epoches, train_loss, train_mean_dice))

        # 验证模型
        net.eval()
        for val_batch, ((input, mask), file_name) in tqdm(enumerate(val_loader, 1)):
            val_X = input.to(device)
            val_y = mask.to(device)
            pred = net(val_X)
            pred = torch.sigmoid(pred)
            # ortho_loss = orth_lambda*ortho_loss.to(val_X.device)
            val_loss = criterion(pred, val_y)  # + ortho_loss.mean()
            val_losses.append(val_loss.item())
            pred = pred.cpu().detach()
            val_class_dice = []
            for i in range(1, num_class):
                val_class_dice.append(diceCoeffv2(pred[:, i:i + 1, :], mask[:, i:i + 1, :]))
            mean_dice_val = sum(val_class_dice) / len(val_class_dice)
            val_dice = val_dice + mean_dice_val
            # val_class_dices = val_class_dices+np.array(val_class_dice)
        val_mean_dice = val_dice / (len(val_loader))
        val_loss = np.average(val_losses)

        val_class_dices = val_class_dices

        # val_mean_dice = val_class_dices.sum() / val_class_dices.size

        val_writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)
        val_writer.add_scalar('main_loss', val_loss, epoch)
        val_writer.add_scalar('main_dice', val_mean_dice, epoch)

        # print('val_loss: {:.4} - val_mean_dice: {:.4} - bladder: {:.4}- tumor: {:.4}'
        #     .format(val_loss, val_mean_dice, val_class_dices[0], val_class_dices[1]))
        if epoch == 1:
            print('val_loss: {:.4} - val_mean_dice: {:.4}'
                  .format(val_loss, val_mean_dice))
        else:
            print('val_loss: {:.4} - val_mean_dice: {:.4} - best score: {:.4}'
                  .format(val_loss, val_mean_dice, early_stopping.best_score))
        print('lr: {}'.format(optimizer.param_groups[0]['lr']))

        early_stopping(val_mean_dice, net, epoch)
        if early_stopping.early_stop:
            print("Early stopping")
            # 结束��型训练
            break

    print('----------------------------------------------------------')
    print('save epoch {}'.format(early_stopping.save_epoch))
    print('stoped epoch {}'.format(epoch))
    print('----------------------------------------------------------')


if __name__ == '__main__':
    # import os
    # os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    main()
