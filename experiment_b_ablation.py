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
    """Scorer, relaxation, Gumbel과 entropy 통제를 같은 데이터와 구조로 비교한다."""
    split_batches.validate()
    records = []
    for name, variant in build_ablation_variants(model_config).items():
        factory = partial(LearnedTokenDownstream, model_config, variant)
        for seed in train_config.seeds:
            # 각 run에서 모델과 optimizer를 새로 만든다. Gumbel은 별도 RNG를 쓴다.
            _, test = fit_and_test(factory, seed, split_batches, train_config)
            records.append(AblationRecord(name, variant, seed, test.accuracy, test.macro_f1))
    # MLP Attention과 MLP No-Gumbel은 학습 방식과 선택 임베딩의 가중치가 함께 달라진다.
    return records
