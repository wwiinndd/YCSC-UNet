import torch
import torch.nn as nn

class Strt(nn.Module):
    def __init__(self, inc, outc):
        super(Strt, self).__init__()
        self.conv = nn.Conv2d(inc, outc, 1)

    def forward(self, x):
        x = self.conv(x)

        return x

class OPut(nn.Module):
    def __init__(self, inc, outc):
        super(OPut, self).__init__()
        self.conv = nn.Conv2d(inc, outc, 1)

    def forward(self, x):
        x = self.conv(x)

        return x

class LRSAE(nn.Module):
    def __init__(self, inc, outc):
        super(LRSAE, self).__init__()
        self.conv0 = nn.Conv2d(inc, outc, kernel_size= 1, padding=0)
        self.bn0 = nn.BatchNorm2d(outc, affine=True)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.gelu = nn.GELU()
        self.dropout = nn.Dropout(0.3)

        self.SpalAtt_0 = nn.Conv2d(outc, 32, kernel_size=1, padding=0)
        self.SpalAtt_1 = nn.Conv2d(32, 16, kernel_size=1, padding=0)
        self.SpalAtt_2 = nn.Conv2d(16, 1, kernel_size=1, padding=0)

        self.conv1_0 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.bn1_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_1 = nn.Conv2d(outc, outc, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_2 = nn.Conv2d(outc, outc, kernel_size=5, padding=2)
        self.bn1_2 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_0_0 = nn.Conv2d(2 * outc, outc, kernel_size=1, padding=0)
        self.bn1_0_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_1_0 = nn.Conv2d(2 * outc, outc, kernel_size=1, padding=0)
        self.bn1_1_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_2_0 = nn.Conv2d(2 * outc, outc, kernel_size=1, padding=0)
        self.bn1_2_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv2_0 = nn.Conv2d(3 * outc, outc, kernel_size=3, padding=1)
        self.bn2_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout0_0 = nn.Conv2d(2 * outc, outc, kernel_size=5, padding=2)
        self.bnout0_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout0_1 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.bnout0_1 = nn.BatchNorm2d(outc, affine=True)

        self.convout1_0 = nn.Conv2d(2  * outc, outc, kernel_size=3, padding=1)
        self.bnout1_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout1_1 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.bnout1_1 = nn.BatchNorm2d(outc, affine=True)

        self.lconv0 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.lbn0 = nn.BatchNorm2d(outc, affine=True)

        self.lconv1 = nn.Conv2d(outc, outc, kernel_size=3, padding=1)
        self.lbn1 = nn.BatchNorm2d(outc, affine=True)

        self.lconv2 = nn.Conv2d(2 * outc, outc, kernel_size=3, padding=1)
        self.lbn2 = nn.BatchNorm2d(outc, affine=True)

        self.lconv3 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.lbn3 = nn.BatchNorm2d(outc, affine=True)

        self.sig = nn.Softmax()

    def forward(self, x):
        x0 = self.conv0(x)
        x0 = self.bn0(x0)
        x0 = self.relu(x0)

        sa0 = self.SpalAtt_0(x0)
        sa0 = self.gelu(sa0)
        sa0 = self.SpalAtt_1(sa0)
        sa0 = self.SpalAtt_2(sa0)
        sa0 = self.gelu(sa0)
        sa0 = self.sig(sa0)

        x1_0 = self.conv1_0(x0)
        x1_0 = self.bn1_0(x1_0)
        x1_0 = self.relu(x1_0)
        x1_0 = torch.cat((x1_0, sa0 * x1_0), dim=1)
        x1_0 = self.conv1_0_0(x1_0)
        x1_0 = self.bn1_0_0(x1_0)
        x1_0 = self.relu(x1_0)

        x1_1 = self.conv1_1(x0)
        x1_1 = self.bn1_1(x1_1)
        x1_1 = self.relu(x1_1)
        x1_1 = torch.cat((x1_1, sa0 * x1_1), dim=1)
        x1_1 = self.conv1_1_0(x1_1)
        x1_1 = self.bn1_1_0(x1_1)
        x1_1 = self.relu(x1_1)

        x1_2 = self.conv1_2(x0)
        x1_2 = self.bn1_2(x1_2)
        x1_2 = self.relu(x1_2)
        x1_2 = torch.cat((x1_2, sa0 * x1_2), dim=1)
        x1_2 = self.conv1_2_0(x1_2)
        x1_2 = self.bn1_2_0(x1_2)
        x1_2 = self.relu(x1_2)

        x1 = torch.cat((x1_0, x1_1, x1_2), dim=1)

        x2_0 = self.conv2_0(x1)
        x2_0 = self.bn2_0(x2_0)
        x2_0 = self.relu(x2_0)
        x2_0 = self.dropout(x2_0)

        xout = torch.cat((x2_0, x0 * sa0), dim=1)
        xout = self.convout0_0(xout)
        xout = self.bnout0_0(xout)
        xout = self.relu(xout)

        xout = self.convout0_1(xout)
        xout = self.bnout0_1(xout)
        xout = self.relu(xout)

        xout = torch.cat((xout, x0 * sa0), dim=1)
        xout = self.convout1_0(xout)
        xout = self.bnout1_0(xout)
        xout = self.relu(xout)

        xout = self.convout1_1(xout)
        xout = self.bnout1_1(xout)
        xout = self.relu(xout)

        xout1 = self.lconv0(xout)
        xout1 = self.lbn0(xout1)
        xout1 = self.relu(xout1)

        xout1 = self.lconv1(xout1)
        xout1 = self.lbn1(xout1)
        xout1 = self.relu(xout1)

        xout1 = torch.cat((xout1, xout), dim=1)

        xout1 = self.lconv2(xout1)
        xout1 = self.lbn2(xout1)
        xout1 = self.relu(xout1)

        # xout1 = torch.cat((xout1, xout), dim=1)

        xout1 = self.lconv3(xout1)
        xout1 = self.lbn3(xout1)
        xout1 = self.relu(xout1)


        return xout

class DLRCAE(nn.Module):
    def __init__(self, inc, outc):
        super(DLRCAE, self).__init__()
        self.conv0 = nn.Conv2d(inc, outc, kernel_size= 1, padding=0)
        self.bn0 = nn.BatchNorm2d(outc, affine=True)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.gelu = nn.GELU()

        self.c_att0 = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.c_att1 = nn.AdaptiveMaxPool2d(output_size=(1, 1))

        self.alnr0_0 = nn.Linear(outc, 1024)
        self.alnr0_1 = nn.Linear(1024, 512)
        self.alnr0_2 = nn.Linear(512, 256)
        self.alnr0_3 = nn.Linear(256, outc)

        self.mlnr0_0 = nn.Linear(outc, 1024)
        self.mlnr0_1 = nn.Linear(1024, 512)
        self.mlnr0_2 = nn.Linear(512, 256)
        self.mlnr0_3 = nn.Linear(256, outc)

        self.conv1_0 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.bn1_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_1 = nn.Conv2d(outc, outc, kernel_size=3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_2 = nn.Conv2d(outc, outc, kernel_size=5, padding=2)
        self.bn1_2 = nn.BatchNorm2d(outc, affine=True)

        self.conv1_0_0 = nn.Conv2d(3 * outc, outc, kernel_size=1, padding=0)
        self.bn1_0_0 = nn.BatchNorm2d(outc, affine=True)
        self.conv1_1_0 = nn.Conv2d(3 * outc, outc, kernel_size=1, padding=0)
        self.bn1_1_0 = nn.BatchNorm2d(outc, affine=True)
        self.conv1_2_0 = nn.Conv2d(3 * outc, outc, kernel_size=1, padding=0)
        self.bn1_2_0 = nn.BatchNorm2d(outc, affine=True)

        self.conv2_0 = nn.Conv2d(3 * outc, outc, kernel_size=3, padding=1)
        self.bn2_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout0_0 = nn.Conv2d(3 * outc, outc, kernel_size=5, padding=2)
        self.bnout0_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout0_1 = nn.Conv2d(outc, outc, kernel_size=1, padding=0)
        self.bnout0_1 = nn.BatchNorm2d(outc, affine=True)

        self.convout1_0 = nn.Conv2d(3 * outc, outc, kernel_size=3, padding=1)
        self.bnout1_0 = nn.BatchNorm2d(outc, affine=True)

        self.convout1_1 = nn.Conv2d(3 * outc, outc, kernel_size=1, padding=0)
        self.bnout1_1 = nn.BatchNorm2d(outc, affine=True)

        self.sig = nn.Sigmoid()

    def forward(self, x):
        x0 = self.conv0(x)
        x0 = self.bn0(x0)
        x0 = self.relu(x0)

        a0 = self.c_att0(x0)
        a0 = a0.squeeze(dim=2).squeeze(dim=2)
        a0 = self.alnr0_0(a0)
        a0 = self.gelu(a0)
        a0 = self.alnr0_1(a0)
        a0 = self.alnr0_2(a0)
        a0 = self.alnr0_3(a0)
        a0 = self.gelu(a0)
        a0 = a0.view(a0.size(0), a0.size(1), 1, 1)
        a0 = self.sig(a0)

        ma0 = self.c_att1(x0)
        ma0 = ma0.squeeze(dim=2).squeeze(dim=2)
        ma0 = self.mlnr0_0(ma0)
        ma0 = self.gelu(ma0)
        ma0 = self.mlnr0_1(ma0)
        ma0 = self.mlnr0_2(ma0)
        ma0 = self.mlnr0_3(ma0)
        ma0 = self.gelu(ma0)
        ma0 = ma0.view(ma0.size(0), ma0.size(1), 1, 1)
        ma0 = self.sig(ma0)

        x1_0 = self.conv1_0(x0)
        x1_0 = self.bn1_0(x1_0)
        x1_0 = self.relu(x1_0)
        x1_0 = torch.cat((x1_0, a0 * x1_0, ma0 * x1_0), dim=1)
        x1_0 = self.conv1_0_0(x1_0)
        x1_0 = self.bn1_0_0(x1_0)
        x1_0 = self.relu(x1_0)

        x1_1 = self.conv1_1(x0)
        x1_1 = self.bn1_1(x1_1)
        x1_1 = self.relu(x1_1)
        x1_1 = torch.cat((x1_1, a0 * x1_1, ma0 * x1_1), dim=1)
        x1_1 = self.conv1_1_0(x1_1)
        x1_1 = self.bn1_1_0(x1_1)
        x1_1 = self.relu(x1_1)

        x1_2 = self.conv1_2(x0)
        x1_2 = self.bn1_2(x1_2)
        x1_2 = self.relu(x1_2)
        x1_2 = torch.cat((x1_2, a0 * x1_2, ma0 * x1_2), dim=1)
        x1_2 = self.conv1_2_0(x1_2)
        x1_2 = self.bn1_2_0(x1_2)
        x1_2 = self.relu(x1_2)

        x1 = torch.cat((x1_0, x1_1, x1_2), dim=1)

        x2_0 = self.conv2_0(x1)
        # raise Exception(f"{ao1.shape} {x3_0.shape}")
        x2_0 = self.bn2_0(x2_0)
        x2_0 = self.relu(x2_0)

        xout = torch.cat((x2_0, x0 * a0, x0 * ma0), dim=1)
        xout = self.convout0_0(xout)
        xout = self.bnout0_0(xout)
        xout = self.relu(xout)

        xout = self.convout0_1(xout)
        xout = self.bnout0_1(xout)
        xout = self.relu(xout)

        xout = torch.cat((xout, x0 * a0, x0 * ma0), dim=1)
        xout = self.convout1_0(xout)
        xout = self.bnout1_0(xout)
        xout = self.relu(xout)

        xout = torch.cat((xout, x0 * a0, x0 * ma0), dim=1)
        xout = self.convout1_1(xout)
        xout = self.bnout1_1(xout)
        xout = self.relu(xout)

        return xout

class UpP(nn.Module):
    def __init__(self, inc, outc):
        super(UpP, self).__init__()
        self.avpconv = nn.AdaptiveAvgPool2d(output_size=(1, 1))
        self.gelu = nn.GELU()
        self.sftmax = nn.Softmax(dim=1)
        self.mxpconv = nn.MaxPool2d(kernel_size= 3, stride= 1,padding= 1)

        self.conv0 = nn.Conv2d(inc, outc, kernel_size=1, padding=0)
        self.bn0 = nn.BatchNorm2d(outc, affine=True)


        self.alnr0_0 = nn.Linear(outc, 1024)
        self.alnr0_1 = nn.Linear(1024, 512)
        self.alnr0_2 = nn.Linear(512, 256)
        self.alnr0_3 = nn.Linear(256, outc)

        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv2_0 = nn.Conv2d(2 * outc, outc, kernel_size=5, stride=1, padding=2)
        self.bn2_0= nn.BatchNorm2d(outc, affine=True)

        self.conv2_1 = nn.Conv2d(outc, outc, kernel_size=1, stride=1)
        self.bn2_1 = nn.BatchNorm2d(outc, affine=True)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        x = self.up(x)

        x0_0 = self.conv0(x)
        x0_0 = self.bn0(x0_0)
        x0_0 = self.relu(x0_0)

        a0 = self.avpconv(x0_0)
        a0 = a0.squeeze(dim=2).squeeze(dim=2)
        a0 = self.alnr0_0(a0)
        a0 = self.gelu(a0)
        a0 = self.alnr0_1(a0)
        a0 = self.alnr0_2(a0)
        a0 = self.alnr0_3(a0)
        a0 = self.gelu(a0)
        a0 = a0.view(a0.size(0), a0.size(1), 1, 1)
        a0 = self.sftmax(a0)

        x1 = torch.cat((x0_0, x0_0 * a0), dim=1)

        x1 = self.conv2_0(x1)
        x1 = self.bn2_0(x1)
        x1 = self.relu(x1)

        x1 = self.conv2_1(x1)
        x1 = self.bn2_1(x1)
        x1 = self.relu(x1)

        return x1

class BaseP(nn.Module):
    def __init__(self, inc, outc):
        super(BaseP, self).__init__()
        self.conv1 = nn.Conv2d(inc, outc, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(outc, affine=True)
        self.relu = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        return x

class YCSC(nn.Module):
    def __init__(self, in_c, n_class):
        super(YCSC, self).__init__()
        self.strt = Strt(in_c, 16)
        self.BaseP = BaseP(in_c, 16)

        self.LRSAE1 = LRSAE(16, 16)
        self.LRSAE1_1 = DLRCAE(16, 16)

        self.LRSAE2 = LRSAE(24, 32)
        self.LRSAE2_1 = DLRCAE(32, 32)

        self.LRSAE3 = LRSAE(48, 64)
        self.LRSAE3_1 = DLRCAE(64, 64)

        self.LRSAE4 = LRSAE(96, 128)
        self.LRSAE4_1 = DLRCAE(128, 128)

        self.LRSAE5 = LRSAE(192, 256)
        self.LRSAE5_1 = DLRCAE(256, 256)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.DownBP1 = LRSAE(16, 8)

        self.DownBP2 = LRSAE(16, 16)
        self.DownBP2u0 = DLRCAE(16, 16)

        self.DownBP3 = LRSAE(16, 32)
        self.DownBP3u0 = DLRCAE(32, 32)
        self.DownBP3u1 = LRSAE(32, 32)

        self.DownBP4 = LRSAE(16, 64)
        self.DownBP4u0 = DLRCAE(64, 64)
        self.DownBP4u1 = LRSAE(64, 64)
        self.DownBP4u2 = DLRCAE(64, 64)

        self.UpP0 = UpP(256, 256)
        self.UpP1 = UpP(384, 128)
        self.UpP2 = UpP(192, 64)
        self.UpP3 = UpP(96, 32)
        self.UpP4 = UpP(48, 16)

        self.OPut = OPut(16 , n_class)
        self.relu = nn.ReLU()

    def forward(self, x):
        b = self.BaseP(x)
        x = self.strt(x)

        #16
        x1 = self.LRSAE1(x)
        x1 = self.LRSAE1_1(x1)
        x1 = self.maxpool(x1)

        b1 = self.DownBP1(b)
        b1 = self.maxpool(b1)
        x2 = torch.cat((x1, b1), 1)

        #32
        x2 = self.LRSAE2(x2)
        x2 = self.LRSAE2_1(x2)
        x2 = self.maxpool(x2)

        b2 = self.DownBP2(b)
        b2 = self.maxpool(b2)

        b2 = self.DownBP2u0(b2)
        b2 = self.maxpool(b2)
        x3 = torch.cat((x2, b2), 1)

        #64
        x3 = self.LRSAE3(x3)
        x3 = self.LRSAE3_1(x3)
        x3 = self.maxpool(x3)

        b3 = self.DownBP3(b)
        b3 = self.maxpool(b3)

        b3 = self.DownBP3u0(b3)
        b3 = self.maxpool(b3)

        b3 = self.DownBP3u1(b3)
        b3 = self.maxpool(b3)
        x4 = torch.cat((x3, b3), 1)

        #128
        x4 = self.LRSAE4(x4)
        x4 = self.LRSAE4_1(x4)
        x4 = self.maxpool(x4)

        b4 = self.DownBP4(b)
        b4 = self.maxpool(b4)

        b4 = self.DownBP4u0(b4)
        b4 = self.maxpool(b4)

        b4 = self.DownBP4u1(b4)
        b4 = self.maxpool(b4)

        b4 = self.DownBP4u2(b4)
        b4 = self.maxpool(b4)

        x5 = torch.cat((x4, b4), 1)

        #256
        x5 = self.LRSAE5(x5)
        x5 = self.LRSAE5_1(x5)
        x5 = self.maxpool(x5)
        x5_1 = self.UpP0(x5)

        x6 = torch.cat((x5_1, x4), 1)
        # raise Exception("{}, {}".format(x6.shape, x41.shape))

        #384
        x7 = self.UpP1(x6)
        # raise Exception("{}, {}".format(x7.shape, x3.shape))
        x8 = torch.cat((x7, x3), 1)

        #192
        x9 = self.UpP2(x8)
        x10 = torch.cat((x9, x2), 1)

        #96
        x11 = self.UpP3(x10)
        x12 = torch.cat((x11, x1), 1)

        #48
        x13 = self.UpP4(x12)

        out = self.OPut(x13)
        out = self.relu(out)

        # raise Exception("{}".format(out.shape))
        return out

    def name(self):
        return "M_ANA"




