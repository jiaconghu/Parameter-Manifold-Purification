import torch

from models.position.positional_embedding import PositionalEmbedding
from options import EmbeddingsConfig

def load_positional_embedding(cfg: EmbeddingsConfig, device: torch.device) -> PositionalEmbedding:
    return PositionalEmbedding(cfg, device)
