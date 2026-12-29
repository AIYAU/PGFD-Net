from __future__ import annotations


from torch import nn


class Mapping(nn.Module):

    def __init__(self, in_dimension: int, out_dimension: int):
        super().__init__()
        self.preconv = nn.Conv2d(in_dimension, out_dimension, 1, 1, bias=False)
        self.preconv_bn = nn.BatchNorm2d(out_dimension)

    def forward(self, x):
        return self.preconv_bn(self.preconv(x))
