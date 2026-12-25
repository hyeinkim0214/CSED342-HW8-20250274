"""Compare pre- and post-normalization with identical projection initialization."""
import torch
from torch import nn
from model import GPT as BaseGPT, causal_lm_loss, generate, get_batch, train_step
from model_refined_config import GPTConfig

class PreNormBlock(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.attn, self.mlp = block.attn, block.mlp
        self.ln_1, self.ln_2 = block.ln_1, block.ln_2

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))

class GPT(BaseGPT):
    def __init__(self, config):
        super().__init__(config)
        if config.pre_norm:
            self.blocks = nn.ModuleList(PreNormBlock(b) for b in self.blocks)
            self.ln_f = nn.LayerNorm(config.n_embd)

    def forward(self, idx):
        if not self.config.pre_norm:
            return super().forward(idx)
        positions = torch.arange(idx.size(1), device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(positions))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))
