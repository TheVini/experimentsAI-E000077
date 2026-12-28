import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gru_params(din, hidden=64):
    return 3 * (hidden * din + hidden * hidden + 2 * hidden) + hidden + 1


class S4DLayer(nn.Module):
    """Diagonal linear state space layer (S4D-Lin initialisation, Gu et al. 2022): per channel h, N2 complex modes with
    A_n = -exp(a_n) + i*pi*n (a_n initialised so that Re A = -0.5), step size dt_h (log-uniform in [1e-3, 1e-1] times dt_scale, learned),
    complex output matrix C, B = 1 (absorbed in C), zero-order-hold discretisation; y = conv(K, u) + D * u with a causal FFT convolution."""

    def __init__(self, h, n2, dt_scale):
        super().__init__()
        log_dt = torch.rand(h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001) + math.log(dt_scale)
        self.log_dt = nn.Parameter(log_dt)
        self.log_a = nn.Parameter(torch.full((h, n2), math.log(0.5)))
        self.a_im = nn.Parameter(math.pi * torch.arange(n2).float().repeat(h, 1))
        self.c = nn.Parameter(torch.randn(h, n2, 2) * (0.5 ** 0.5))
        self.d = nn.Parameter(torch.randn(h))

    def kernel(self, length):
        dt = self.log_dt.exp().unsqueeze(-1)                                   # h x 1
        A = torch.complex(-self.log_a.exp(), self.a_im)                         # h x n2
        dtA = A * dt
        C = torch.view_as_complex(self.c) * (torch.exp(dtA) - 1) / A            # h x n2
        k = torch.arange(length, device=dt.device)
        return 2 * (C.unsqueeze(-1) * torch.exp(dtA.unsqueeze(-1) * k)).sum(1).real   # h x length

    def forward(self, u):                                                       # u: B x T x h
        T = u.shape[1]
        K = self.kernel(T)
        uf = torch.fft.rfft(u.transpose(1, 2), n=2 * T)
        y = torch.fft.irfft(uf * torch.fft.rfft(K, n=2 * T), n=2 * T)[..., :T]
        return y.transpose(1, 2) + u * self.d


class SSMNet(nn.Module):
    """encoder Linear(din, h) -> 2 x [S4D layer, GELU, Linear(h, h), residual] -> Linear(h, 1)."""

    def __init__(self, din, h, n2=8, dt_scale=1.0, layers=2):
        super().__init__()
        self.enc = nn.Linear(din, h)
        self.layers = nn.ModuleList(S4DLayer(h, n2, dt_scale) for _ in range(layers))
        self.mix = nn.ModuleList(nn.Linear(h, h) for _ in range(layers))
        self.out = nn.Linear(h, 1)

    def forward(self, x):
        z = self.enc(x)
        for s, m in zip(self.layers, self.mix):
            z = z + m(F.gelu(s(z)))
        return self.out(z).squeeze(-1)


def ssm_params(din, h, n2=8, layers=2):
    return (din * h + h) + layers * (4 * h * n2 + h + h + h * h + h) + h + 1


def match_hidden(din, n2=8, layers=2):
    """Channel count h whose trainable parameter count is closest to that of the GRU (hidden 64) on the same input."""
    target = gru_params(din)
    return min(range(4, 200), key=lambda h: abs(ssm_params(din, h, n2, layers) - target))
