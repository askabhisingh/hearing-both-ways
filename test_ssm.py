"""Check models.SSM against the Hugging Face Mamba mixer with identical weights."""
import torch
from transformers import MambaConfig
from transformers.models.mamba.modeling_mamba import MambaMixer
from models import SSM
torch.manual_seed(0); s = SSM(64); m = MambaMixer(MambaConfig(hidden_size=64, state_size=16, expand=2, conv_kernel=4, time_step_rank=s.r, use_bias=True, use_conv_bias=True), 0)
P = {'in_proj': s.inp, 'conv1d': s.conv, 'x_proj': s.x, 'dt_proj': s.dt, 'out_proj': s.out}
with torch.no_grad():
    for a, b in P.items():
        getattr(m, a).weight.copy_(b.weight)
        if b.bias is not None: getattr(m, a).bias.copy_(b.bias)
    m.A_log.copy_(s.logA); m.D.copy_(s.D); x = torch.randn(2, 100, 64); a = s(x) - x; b = m(s.norm(x)); b = b[0] if isinstance(b, tuple) else b
print('max abs difference', (a - b).abs().max().item(), 'output scale', b.abs().mean().item()); assert torch.allclose(a, b, atol=1e-5)
