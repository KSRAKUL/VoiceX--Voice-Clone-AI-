"""Convolutional building blocks of the tone-colour converter."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm

LRELU_SLOPE = 0.1


def same_padding(kernel_size: int, dilation: int = 1) -> int:
    return (kernel_size - 1) * dilation // 2


class WaveNet(nn.Module):
    """Gated convolution stack conditioned on a speaker embedding."""

    def __init__(self, channels: int, kernel_size: int, n_layers: int, gin_channels: int):
        super().__init__()
        self.channels = channels
        self.n_layers = n_layers
        self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * channels * n_layers, 1))
        self.in_layers = nn.ModuleList()
        self.res_skip_layers = nn.ModuleList()
        for i in range(n_layers):
            self.in_layers.append(weight_norm(
                nn.Conv1d(channels, 2 * channels, kernel_size, padding=same_padding(kernel_size))
            ))
            out_channels = channels if i == n_layers - 1 else 2 * channels
            self.res_skip_layers.append(weight_norm(nn.Conv1d(channels, out_channels, 1)))

    def forward(self, x, g):
        output = torch.zeros_like(x)
        conditions = self.cond_layer(g).chunk(self.n_layers, dim=1)
        for i, condition in enumerate(conditions):
            # The first half of the channels is the tanh signal, the second its sigmoid gate.
            signal, gate = (self.in_layers[i](x) + condition).chunk(2, dim=1)
            h = self.res_skip_layers[i](torch.tanh(signal) * torch.sigmoid(gate))
            if i < self.n_layers - 1:
                residual, skip = h.chunk(2, dim=1)
                x = x + residual
                output = output + skip
            else:
                output = output + h
        return output


class ResBlock(nn.Module):
    """HiFi-GAN residual block with growing dilation."""

    def __init__(self, channels: int, kernel_size: int, dilations: tuple[int, ...]):
        super().__init__()
        self.convs1 = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel_size, dilation=d,
                                  padding=same_padding(kernel_size, d)))
            for d in dilations
        )
        self.convs2 = nn.ModuleList(
            weight_norm(nn.Conv1d(channels, channels, kernel_size,
                                  padding=same_padding(kernel_size)))
            for _ in dilations
        )

    def forward(self, x):
        for conv1, conv2 in zip(self.convs1, self.convs2):
            h = conv1(F.leaky_relu(x, LRELU_SLOPE))
            h = conv2(F.leaky_relu(h, LRELU_SLOPE))
            x = x + h
        return x
