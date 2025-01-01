import torch
import torch.nn as nn
import spconv.pytorch as spconv
from inplace_abn import InPlaceABN


class ConvBnReLU(nn.Module):
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, stride=1, pad=1,
                 norm_act=InPlaceABN):
        super(ConvBnReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels,
                              kernel_size, stride=stride, padding=pad, bias=False)
        self.bn = norm_act(out_channels)

    def forward(self, x):
        return self.bn(self.conv(x).float())


class BasicSparseConvolutionBlock(nn.Module):
    def __init__(self, inc, outc, ks=3, stride=1, dilation=1, indice_key=None):
        super().__init__()
        # Use a SubMConv if stride=1, otherwise SparseConv for downsampling
        if stride == 1:
            self.conv = spconv.SubMConv3d(
                inc, outc,
                kernel_size=ks,
                dilation=dilation,
                stride=stride,
                padding=ks // 2,
                bias=True,
                indice_key=indice_key
            )
        else:
            self.conv = spconv.SparseConv3d(
                inc, outc,
                kernel_size=ks,
                dilation=dilation,
                stride=stride,
                padding=ks // 2,
                bias=True,
                indice_key=indice_key
            )

        # self.bn = nn.BatchNorm1d(outc)
        # self.relu = nn.ReLU(inplace=True)
        self.bn = spconv.SparseBatchNorm(outc)
        self.relu = spconv.SparseReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor):
        out = self.conv(x)
        # out.features = self.bn(out.features)
        # out.replace_feature(self.bn(out.features))
        out = self.bn(out)
        # out.features = self.relu(out.features)
        # out.replace_feature(self.relu(out.features))
        out = self.relu(out)
        return out


class BasicSparseDeconvolutionBlock(nn.Module):
    def __init__(self, inc, outc, ks=3, stride=1, indice_key=None):
        super().__init__()
        self.conv = spconv.SparseInverseConv3d(
            inc, outc,
            kernel_size=ks,
            bias=True,
            indice_key=indice_key
        )

        # self.bn = nn.BatchNorm1d(outc)
        # self.relu = nn.ReLU(inplace=True)
        self.bn = spconv.SparseBatchNorm(outc)
        self.relu = spconv.SparseReLU(inplace=True)

    def forward(self, x: spconv.SparseConvTensor):
        out = self.conv(x)
        # out.features = self.bn(out.features)
        # out.features = self.relu(out.features)
        out = self.bn(out)
        out = self.relu(out)
        return out


class SparseCostRegNet(nn.Module):
    """
    Sparse cost regularization network using spconv.
    Requires spconv.SparseConvTensor as input.
    """

    def __init__(self, d_in, d_out=8):
        super(SparseCostRegNet, self).__init__()
        self.d_in = d_in
        self.d_out = d_out

        # Define layers
        self.conv0 = BasicSparseConvolutionBlock(d_in, d_out)

        self.conv1 = BasicSparseConvolutionBlock(d_out, 16, stride=2, indice_key="down_8_16")
        self.conv2 = BasicSparseConvolutionBlock(16, 16)

        self.conv3 = BasicSparseConvolutionBlock(16, 32, stride=2, indice_key="down_16_32")
        self.conv4 = BasicSparseConvolutionBlock(32, 32)

        self.conv5 = BasicSparseConvolutionBlock(32, 64, stride=2, indice_key="down_32_64")
        self.conv6 = BasicSparseConvolutionBlock(64, 64)

        self.conv7 = BasicSparseDeconvolutionBlock(64, 32, ks=3, stride=2, indice_key="down_32_64")
        self.conv9 = BasicSparseDeconvolutionBlock(32, 16, ks=3, stride=2, indice_key="down_16_32")
        self.conv11 = BasicSparseDeconvolutionBlock(16, d_out, ks=3, stride=2, indice_key="down_8_16")

        self.to_dense = spconv.ToDense()

    def forward(self, x: spconv.SparseConvTensor):
        # Forward pass
        conv0 = self.conv0(x)                  # d_in -> d_out
        conv2 = self.conv2(self.conv1(conv0))  # down to 16 channels and back
        conv4 = self.conv4(self.conv3(conv2))  # down to 32 channels and back

        x = self.conv6(self.conv5(conv4))      # down to 64 and back
        x_res = self.conv7(x)
        # Add features (assumes same indices and shape)
        assert torch.equal(conv4.indices, x_res.indices)
        # conv4.features = conv4.features + x_res.features
        conv4 = conv4.replace_feature(conv4.features + x_res.features)
        x = conv4
        del conv4

        x_res = self.conv9(x)
        assert torch.equal(conv2.indices, x_res.indices)
        # conv2.features = conv2.features + x_res.features
        conv2 = conv2.replace_feature(conv2.features + x_res.features)
        x = conv2
        del conv2

        x_res = self.conv11(x)
        assert torch.equal(conv0.indices, x_res.indices)
        # conv0.features = conv0.features + x_res.features
        conv0 = conv0.replace_feature(conv0.features + x_res.features)
        x = conv0
        del conv0

        # Return just the features
        return self.to_dense(x)