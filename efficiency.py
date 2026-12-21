from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from config import ModelConfig
from data_contract import EmbeddingBatch


def compute_flops(config: ModelConfig, model_kind: str) -> int:
    """Nominal dense matrix FLOPs per document, counting each multiply-accumulate as two FLOPs."""
    length, budget, width = config.max_length, config.token_budget, config.embedding_dim
    d, ff, h = config.d_model, config.d_ff, config.scorer_hidden_dim
    layers, classes = config.num_layers, config.num_classes

    if model_kind == "mean_mlp":
        return 2 * (width * 256 + 256 * classes)
    if model_kind not in {"full_token", "random", "first_k", "fixed_pooling",
                          "attention_topk", "hybrid_selector"}:
        raise ValueError(f"Unknown comparison model: {model_kind}")

    n = length if model_kind == "full_token" else budget
    # Add the classifier to the five terms in Eq. 20. AttentionTopK uses the same MLP cost.
    scorer = 2 * length * (width * h + h) if model_kind in {"attention_topk", "hybrid_selector"} else 0
    input_projection = 2 * n * width * d
    attention_projections = 8 * n * d ** 2
    quadratic_attention = 4 * n ** 2 * d
    feed_forward = 4 * n * d * ff
    classifier = 2 * d * classes
    # Matrix counts exclude pooling, elementwise rescaling, sorting, and gathering.
    return scorer + input_projection + layers * (attention_projections + quadratic_attention + feed_forward) + classifier


@dataclass(frozen=True)
class CachedTiming:
    ms_per_sample: float
    wall_clock_samples_per_second: float


@torch.inference_mode()
def time_cached_batch(model: nn.Module, batch: EmbeddingBatch,
                      warmup: int = 5, repeats: int = 20) -> CachedTiming:
    """Time the selector through the prediction head with H already on the target device."""
    if warmup < 0 or repeats < 1 or batch.embeddings.size(0) == 0:
        raise ValueError("Provide a nonempty batch, a nonnegative warmup, and at least one repetition.")
    model.eval()
    device = batch.embeddings.device
    for _ in range(warmup):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for _ in range(repeats):
        model(batch)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    samples = repeats * batch.embeddings.size(0)
    # Wall-clock time includes Python calls and synchronization overhead.
    return CachedTiming(1000 * elapsed / samples, samples / elapsed)
