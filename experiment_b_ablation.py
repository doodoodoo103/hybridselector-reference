from dataclasses import dataclass
from functools import partial

from config import ModelConfig, SelectionConfig, TrainConfig
from data_contract import SplitBatches
from models import LearnedTokenDownstream
from training import fit_and_test


@dataclass(frozen=True)
class AblationRecord:
    variant_name: str
    variant: SelectionConfig
    seed: int
    test_accuracy: float | None = None
    test_macro_f1: float | None = None


def build_ablation_variants(config: ModelConfig) -> dict[str, SelectionConfig]:
    weight = config.lambda_entropy
    return {
        "Linear + AttentionTopK": SelectionConfig("linear", "attention", False, weight),
        "MLP + AttentionTopK": SelectionConfig("mlp", "attention", False, weight),
        "MLP + No-Gumbel RelaxedTopK": SelectionConfig("mlp", "relaxed", False, weight),
        "Linear + Gumbel RelaxedTopK": SelectionConfig("linear", "relaxed", True, weight),
        "MLP + Gumbel RelaxedTopK": SelectionConfig("mlp", "relaxed", True, weight),
        "MLP + Gumbel RelaxedTopK (lambda_sp=0)": SelectionConfig("mlp", "relaxed", True, 0.0),
    }


def describe_scorer_ablation(split_batches: SplitBatches, model_config: ModelConfig,
                             train_config: TrainConfig) -> list[AblationRecord]:
    """Compare scorers, relaxation, Gumbel noise, and entropy on shared data and architecture."""
    split_batches.validate()
    records = []
    for name, variant in build_ablation_variants(model_config).items():
        factory = partial(LearnedTokenDownstream, model_config, variant)
        for seed in train_config.seeds:
            # Each run creates a new model and optimizer. Gumbel sampling uses a separate RNG.
            _, test = fit_and_test(factory, seed, split_batches, train_config)
            records.append(AblationRecord(name, variant, seed, test.accuracy, test.macro_f1))
    # MLP AttentionTopK and MLP No-Gumbel differ in both gradient path and embedding weights.
    return records
