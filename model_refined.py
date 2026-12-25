"""Four-head ablation with the same embedding width and parameter budget."""
from model import GPT, causal_lm_loss, generate, get_batch, train_step
from model_refined_config import GPTConfig
