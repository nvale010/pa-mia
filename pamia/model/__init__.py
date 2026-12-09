import torch
import argparse

from sentence_transformers import SentenceTransformer

from .base_model import BaseLLM, APILLM  # noqa: F403,F401
from .lazy_hf import LazyHF  # noqa: F403,F401


def get_model(rank: int, args: argparse.Namespace) -> BaseLLM:
    return LazyHF(model_name_or_path=args.model_name_or_path, rank=rank)


def get_embedder(rank: int, args: argparse.Namespace) -> SentenceTransformer:
    device = "cpu" if not torch.cuda.is_available() else f"cuda:{rank}"
    model = SentenceTransformer(args.embedding_model, device=device)
    model.eval()
    return model
