from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from torch import nn

from config import ModelConfig, SelectionConfig, TrainConfig
from data_contract import SplitBatches
from efficiency import compute_flops, time_cached_batch
from models import FixedTokenDownstream, FullTokenDownstream, LearnedTokenDownstream, MeanPoolingMLP
from training import fit_and_test


@dataclass
class ComparisonRecord:
    model_name: str
    seed: int
    test_accuracy: float | None = None
    test_macro_f1: float | None = None
    cached_arithmetic_flops: int | None = None
    cached_ms_per_sample: float | None = None
    wall_clock_samples_per_second: float | None = None


def build_comparison_models(config: ModelConfig) -> dict[str, Callable[[int], nn.Module]]:
    attention = SelectionConfig("mlp", "attention", False, 0.0)
    hybrid = SelectionConfig("mlp", "relaxed", True, config.lambda_entropy)
    return {
        "full_token": lambda seed: FullTokenDownstream(config),
        "mean_mlp": lambda seed: MeanPoolingMLP(config),
        "random": partial(FixedTokenDownstream, config, "random"),
        "first_k": partial(FixedTokenDownstream, config, "first_k"),
        "fixed_pooling": partial(FixedTokenDownstream, config, "fixed_pooling"),
        "attention_topk": partial(LearnedTokenDownstream, config, attention),
        "hybrid_selector": partial(LearnedTokenDownstream, config, hybrid),
    }


def describe_accuracy_cost_comparison(split_batches: SplitBatches, model_config: ModelConfig,
                                      train_config: TrainConfig, *,
                                      measure_cached: bool = False) -> list[ComparisonRecord]:
    """Compare seven models on the same cache. Training starts when this function is called."""
    split_batches.validate()
    records = []
    for name, factory in build_comparison_models(model_config).items():
        for seed in train_config.seeds:
            model, test = fit_and_test(factory, seed, split_batches, train_config)
            record = ComparisonRecord(name, seed, test.accuracy, test.macro_f1,
                                      compute_flops(model_config, name))
            if measure_cached:
                timing = time_cached_batch(model, split_batches.test[0])
                record.cached_ms_per_sample = timing.ms_per_sample
                record.wall_clock_samples_per_second = timing.wall_clock_samples_per_second
            records.append(record)
    # Compare accuracy and cost together. Scoring remains a cost even after reducing the token count.
    # Cached timings start after BERT embeddings are available.
    return records
