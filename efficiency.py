from dataclasses import dataclass
from time import perf_counter

import torch
from torch import nn

from config import ModelConfig
from data_contract import EmbeddingBatch


def compute_flops(config: ModelConfig, model_kind: str) -> int:
    """Nominal dense matrix FLOPs/문서. Multiply–accumulate를 2 FLOPs로 센다."""
    length, budget, width = config.max_length, config.token_budget, config.embedding_dim
    d, ff, h = config.d_model, config.d_ff, config.scorer_hidden_dim
    layers, classes = config.num_layers, config.num_classes

    if model_kind == "mean_mlp":
        return 2 * (width * 256 + 256 * classes)
    if model_kind not in {"full_token", "random", "first_k", "fixed_pooling",
                          "attention_topk", "hybrid_selector"}:
        raise ValueError(f"알 수 없는 비교 모델: {model_kind}")

    n = length if model_kind == "full_token" else budget
    # Eq. 20의 다섯 항에 classifier를 더한다. AttentionTopK의 MLP도 동일한 비용이다.
    scorer = 2 * length * (width * h + h) if model_kind in {"attention_topk", "hybrid_selector"} else 0
    input_projection = 2 * n * width * d
    attention_projections = 8 * n * d ** 2
    quadratic_attention = 4 * n ** 2 * d
    feed_forward = 4 * n * d * ff
    classifier = 2 * d * classes
    # pooling/window 평균, rescaling 등 elementwise 연산 및 sorting/gather는 matrix 집계 밖이다.
    return scorer + input_projection + layers * (attention_projections + quadratic_attention + feed_forward) + classifier


@dataclass(frozen=True)
class CachedTiming:
    ms_per_sample: float
    wall_clock_samples_per_second: float


@torch.inference_mode()
def time_cached_batch(model: nn.Module, batch: EmbeddingBatch,
                      warmup: int = 5, repeats: int = 20) -> CachedTiming:
    """대상 장치에 준비된 H를 사용해 selector부터 head까지의 wall-clock 시간을 잰다."""
    if warmup < 0 or repeats < 1 or batch.embeddings.size(0) == 0:
        raise ValueError("배치와 측정 반복이 필요합니다.")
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
    # CUDA event의 장치 타이밍과 달리 Python 호출과 동기화 비용을 포함한다.
    return CachedTiming(1000 * elapsed / samples, samples / elapsed)
