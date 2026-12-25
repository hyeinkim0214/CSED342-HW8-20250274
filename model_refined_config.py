"""Default settings reproduce the original 4-head trial. Checkpoints store all fields."""
import os
from dataclasses import dataclass

@dataclass
class GPTConfig:
    vocab_size: int = 512
    block_size: int = 128
    n_layer: int = 6
    n_head: int = int(os.getenv("HW8_HEADS", "4"))
    n_embd: int = 256
    dropout: float = float(os.getenv("HW8_DROP", "0.1"))
    pre_norm: bool = os.getenv("HW8_PRE", "0") == "1"
