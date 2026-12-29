"""Temporal cores compared on top of AudioSeal's frozen convolutional front end."""
import math, torch, torch.nn as nn, torch.nn.functional as F

class SSM(nn.Module):
    """Selective state-space (Mamba-1 style) block in plain PyTorch; runs on CPU."""
    def __init__(self, d, N=16, expand=2, k=4, rev=False):
        super().__init__()
        e = d * expand; r = max(1, math.ceil(d / 16))
        self.rev, self.e, self.N, self.r = rev, e, N, r
        self.norm = nn.LayerNorm(d); self.inp = nn.Linear(d, 2 * e)
        self.conv = nn.Conv1d(e, e, k, groups=e, padding=k - 1)
        self.x = nn.Linear(e, r + 2 * N, bias=False); self.dt = nn.Linear(r, e); self.out = nn.Linear(e, d)
        self.logA = nn.Parameter(torch.log(torch.arange(1, N + 1).float()).repeat(e, 1)); self.D = nn.Parameter(torch.ones(e))
        dt = torch.exp(torch.rand(e) * math.log(100) + math.log(1e-3))          # step sizes in [1e-3, 1e-1]
        with torch.no_grad(): self.dt.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
    def forward(self, x):
        res = x; x = self.norm(x)
        if self.rev: x = x.flip(1)
        u, g = self.inp(x).chunk(2, -1); L = u.shape[1]
        u = F.silu(self.conv(u.transpose(1, 2))[..., :L].transpose(1, 2))
        d, B, C = self.x(u).split([self.r, self.N, self.N], -1); d = F.softplus(self.dt(d)).unsqueeze(-1)
        A = torch.exp(-d * self.logA.exp()); Bu = d * B.unsqueeze(2) * u.unsqueeze(-1)
        h = u.new_zeros(u.shape[0], self.e, self.N); ys = []
        for a, b, c in zip(A.unbind(1), Bu.unbind(1), C.unbind(1)):
            h = a * h + b; ys.append((h * c.unsqueeze(1)).sum(-1))
        y = self.out((torch.stack(ys, 1) + u * self.D) * F.silu(g))
        return res + (y.flip(1) if self.rev else y)

class BiSSM(nn.Module):
    def __init__(self, d): super().__init__(); self.f = SSM(d, expand=1); self.b = SSM(d, expand=1, rev=True)
    def forward(self, x): return self.f(x) + self.b(x) - x

class RNN(nn.Module):
    def __init__(self, d, h, bi):
        super().__init__(); self.n = nn.LayerNorm(d); self.l = nn.LSTM(d, h, batch_first=True, bidirectional=bi); self.o = nn.Linear(h * (1 + bi), d)
    def forward(self, x): return x + self.o(self.l(self.n(x))[0])

class Conv(nn.Module):
    def __init__(self, d, m, dil=1):
        super().__init__(); self.n = nn.LayerNorm(d); self.c = nn.Conv1d(d, d, 7, padding=3 * dil, dilation=dil, groups=d)
        self.p = nn.Sequential(nn.Linear(d, m), nn.GELU(), nn.Linear(m, d))
    def forward(self, x): return x + self.p(self.c(self.n(x).transpose(1, 2)).transpose(1, 2))

CORES = {
    'none':    lambda d: nn.Identity(),
    'conv':    lambda d: Conv(d, 256),                                            # 140 ms of context
    'tcn':     lambda d: nn.Sequential(*[Conv(d, 64, x) for x in (1, 4, 16, 64)]),  # ~10 s of context, both directions
    'lstm':    lambda d: RNN(d, 60, False),
    'bilstm':  lambda d: RNN(d, 36, True),
    'mamba':   lambda d: SSM(d),
    'bimamba': lambda d: BiSSM(d),
}
def build(kind, d=64): return nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d), CORES[kind](d), nn.Linear(d, 1))
