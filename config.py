from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    embedding_dim: int = 768
    max_length: int = 128
    token_budget: int = 32
    scorer_hidden_dim: int = 128
    d_model: int = 128
    num_layers: int = 3
    num_heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    num_classes: int = 2
    token_temperature: float = 0.3
    lambda_entropy: float = 1e-3


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 12
    max_grad_norm: float = 1.0
    patience: int = 3
    seeds: tuple[int, ...] = (13, 37, 71)


@dataclass(frozen=True)
class SelectionConfig:
    scorer_kind: str
    selection_kind: str
    use_gumbel: bool
    lambda_entropy: float

    def __post_init__(self) -> None:
        if self.scorer_kind not in {"linear", "mlp"}:
            raise ValueError(f"알 수 없는 scorer: {self.scorer_kind}")
        if self.selection_kind not in {"attention", "relaxed"}:
            raise ValueError(f"알 수 없는 선택 방식: {self.selection_kind}")
        if self.selection_kind == "attention" and self.use_gumbel:
            raise ValueError("AttentionTopK는 결정적 선택만 지원합니다.")
        if self.lambda_entropy < 0:
            raise ValueError("entropy 가중치는 음수가 될 수 없습니다.")
