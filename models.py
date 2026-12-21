import hashlib
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from config import ModelConfig, SelectionConfig
from data_contract import EmbeddingBatch, require_content
from selection import SelectionOutput, TokenSelector, pad_selected


@dataclass
class ClassificationOutput:
    logits: Tensor                          # [B, C]
    selection: SelectionOutput | None = None


def masked_mean(hidden: Tensor, valid: Tensor) -> Tensor:
    # Divide by the number of valid tokens so padding does not dilute the mean.
    return hidden.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1) / valid.sum(dim=1, keepdim=True)


class LightweightEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.projection = nn.Linear(config.embedding_dim, config.d_model)
        # Use the standard PyTorch post-norm Transformer configuration.
        layer = nn.TransformerEncoderLayer(
            config.d_model, config.num_heads, config.d_ff, config.dropout,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        require_content(valid)
        # Frozen BERT embeddings already encode the original positional context.
        # PyTorch ignores keys where the padding mask is True.
        encoded = self.transformer(self.projection(hidden), src_key_padding_mask=~valid)
        return masked_mean(encoded, valid)  # [B, d_model]


class FullTokenDownstream(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.encoder = LightweightEncoder(config)
        self.head = nn.Linear(config.d_model, config.num_classes)

    def forward(self, batch: EmbeddingBatch) -> ClassificationOutput:
        return ClassificationOutput(self.head(self.encoder(batch.embeddings, batch.content_mask)))


class MeanPoolingMLP(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(config.embedding_dim, 256), nn.GELU(),
                                  nn.Dropout(config.dropout), nn.Linear(256, config.num_classes))

    def forward(self, batch: EmbeddingBatch) -> ClassificationOutput:
        require_content(batch.content_mask)
        return ClassificationOutput(self.head(masked_mean(batch.embeddings, batch.content_mask)))


class FixedTokenDownstream(FullTokenDownstream):
    def __init__(self, config: ModelConfig, kind: str, seed: int = 13):
        super().__init__(config)
        if kind not in {"random", "first_k", "fixed_pooling"}:
            raise ValueError(f"Unknown fixed selection method: {kind}")
        self.kind, self.seed, self.budget = kind, seed, config.token_budget

    def forward(self, batch: EmbeddingBatch) -> ClassificationOutput:
        require_content(batch.content_mask)
        values, masks = [], []
        for hidden, valid, example_id in zip(batch.embeddings, batch.content_mask, batch.example_ids):
            content = hidden[valid]  # [L_i, D], in source order
            count = min(self.budget, len(content))
            if self.kind == "fixed_pooling":
                # Consecutive windows differ in size by at most one token.
                segments = torch.tensor_split(content, count, dim=0)
                kept = torch.stack([segment.mean(dim=0) for segment in segments])
            elif self.kind == "random":
                digest = hashlib.sha256(f"{self.seed}:{example_id}".encode()).digest()
                rng = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
                positions = torch.randperm(len(content), generator=rng)[:count].sort().values
                kept = content[positions.to(content.device)]
            else:
                kept = content[:count]
            padded, mask = pad_selected(kept, self.budget)
            values.append(padded)
            masks.append(mask)
        return ClassificationOutput(self.head(self.encoder(torch.stack(values), torch.stack(masks))))


class LearnedTokenDownstream(FullTokenDownstream):
    def __init__(self, config: ModelConfig, variant: SelectionConfig, seed: int = 13):
        # Initialize the encoder and head first to match their initial weights across scorers.
        super().__init__(config)
        self.selector = TokenSelector(config, variant, seed)
        self.lambda_entropy = variant.lambda_entropy

    def forward(self, batch: EmbeddingBatch) -> ClassificationOutput:
        selected = self.selector(batch.embeddings, batch.content_mask)
        summary = self.encoder(selected.selected_embeddings, selected.selected_mask)
        return ClassificationOutput(self.head(summary), selected)
