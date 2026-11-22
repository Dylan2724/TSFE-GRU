import torch
from torch import nn
from torch.nn import init
from torch.optim import lr_scheduler
import os
# from model import fuse
from torch.nn import functional as F
import numpy as np

def get_scheduler(optimizer, opt):  # 学习率调整
    if opt.lr_policy == 'lambda':
        def lambda_rule(epoch):
            lr_l = 1.0 - max(0, epoch + 1 + opt.epoch_count - opt.niter) / float(opt.niter_decay + 1)
            return lr_l

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)  # 自定义调整
    elif opt.lr_policy == 'step':
        scheduler = lr_scheduler.StepLR(optimizer, step_size=opt.lr_decay_iters, gamma=opt.lr_decay_gamma)  # 等间隔调整学习率
    elif opt.lr_policy == 'plateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                   factor=opt.lr_decay_gamma,
                                                   patience=opt.lr_decay_patience,
                                                   min_lr=1e-7)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', opt.lr_policy)
    return scheduler


def init_weights(net, init_type='normal', gain=0.02):  # 权重初始化
    def init_func(m):
        classname = m.__class__.__name__  # hasattr判断m这个对象是否包含weight属性,find返回找到下标
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=gain)
            elif init_type == 'mean_space':
                batchsize, channel, height, weight = list(m.weight.data.size())
                m.weight.data.fill_(1 / (height * weight))
            elif init_type == 'mean_channel':
                batchsize, channel, height, weight = list(m.weight.data.size())
                m.weight.data.fill_(1 / (channel))
            else:
                # print('initialization method [%s] is not implemented' % init_type)
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:
            init.normal_(m.weight.data, 1.0, gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # 会递归调用module中的参数进行初始化


def init_net(net, init_type='normal', init_gain=0.1):
    assert (torch.cuda.is_available())
    net = net.cuda()
    init_weights(net, init_type, gain=init_gain)
    return net

def define_TSFE(input_ch, init_type='normal', init_gain=0.1):
    net = TSFE(channel=input_ch)
    return init_net(net, init_type, init_gain)

def define_Feature_Extraction(input_ch, init_type='normal', init_gain=0.1):
    net = Feature_Extraction(channel=input_ch)
    return init_net(net, init_type, init_gain)

class Feature_Extraction(nn.Module):
    def __init__(self, channel):
        super(Feature_Extraction, self).__init__()

        self.Conv1d1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(1),
            nn.ReLU()
        )
        self.Conv1d2 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(1),
            nn.ReLU()
        )

    def forward(self, x):
        # x的纬度为B*1*6,B为bachsize纬度,假设B=1

        q = self.Conv1d1(x)     #1*1*6
        k = self.Conv1d2(x)     #1*1*6
        kT = torch.transpose(k, dim0=2, dim1=1).contiguous()    #1*6*1
        S = torch.matmul(kT, q) / 6     #1*6*6
        S = F.softmax(S, dim=2)         #1*6*6

        return S




class TSFE(nn.Module):
    def __init__(self, channel):
        super(TSFE, self).__init__()

        self.Feature1 = define_Feature_Extraction(channel)
        self.Feature2 = define_Feature_Extraction(channel)
        self.Feature3 = define_Feature_Extraction(channel)
        self.Feature4 = define_Feature_Extraction(channel)
        self.Feature5 = define_Feature_Extraction(channel)
        self.Feature6 = define_Feature_Extraction(channel)
        self.Feature7 = define_Feature_Extraction(channel)
        self.Feature8 = define_Feature_Extraction(channel)
        self.Feature9 = define_Feature_Extraction(channel)
        self.Feature10 = define_Feature_Extraction(channel)
        self.Conv1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=1, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(1),
            nn.ReLU()
        )
        self.Conv2 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=1, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm1d(1),
            nn.ReLU()
        )
        self.FC = nn.Linear(6, 1, bias=False)

    def forward(self, R):

        #将R分为10个分量，每个分量长度为6
        R1 = R[:, :, 0:6]
        R2 = R[:, :, 6:12]
        R3 = R[:, :, 12:18]
        R4 = R[:, :, 18:24]
        R5 = R[:, :, 24:30]
        R6 = R[:, :, 30:36]
        R7 = R[:, :, 36:42]
        R8 = R[:, :, 42:48]
        R9 = R[:, :, 48:54]
        R10 = R[:, :, 54:60]

        S1 = self.Feature1(R1)
        S2 = self.Feature2(R2)
        S3 = self.Feature3(R3)
        S4= self.Feature4(R4)
        S5 = self.Feature5(R5)
        S6 = self.Feature6(R6)
        S7 = self.Feature7(R7)
        S8 = self.Feature8(R8)
        S9 = self.Feature9(R9)
        S10 = self.Feature10(R10)

        S = S1+S2+S3+S4+S5+S6+S7+S8+S9+S10  #1*6*6 原代码
        V = self.Conv1(R10)     #1*1*6

        r = torch.matmul(V, S)  #1*1*6
        r = self.Conv2(r)   #1*1*6
        r = r.view(-1,6) #转化维度1*1*6—>1*6
        r_prediction = self.FC(r)

        return r_prediction


if __name__ == '__main__':
    model = TSFE(1).cuda() #定义网络，并放置到GPU
    R = torch.randn(1, 1, 60)
    R = R.to('cuda:0') #把R放到GPU
    out = model(R)
    print(out.shape)
