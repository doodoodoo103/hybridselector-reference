from collections.abc import Sequence

import torch
from torch import nn

from config import ModelConfig, TrainConfig
from data_contract import EmbeddingBatch, SplitBatches, TextExample, require_content


def cache_split(examples: Sequence[TextExample], tokenizer, bert: nn.Module,
                model_config: ModelConfig, train_config: TrainConfig) -> list[EmbeddingBatch]:
    """Cache one split using the tokenizer and BERT provided by the caller."""
    bert.requires_grad_(False)
    bert.eval()  # Disable BERT dropout during cache generation.
    device = next(bert.parameters()).device
    batches = []
    with torch.no_grad():
        for start in range(0, len(examples), train_config.batch_size):
            rows = examples[start:start + train_config.batch_size]
            tokens = tokenizer(
                [row.text for row in rows], max_length=model_config.max_length,
                truncation=True, padding="max_length", return_tensors="pt",
                return_special_tokens_mask=True,
            )
            special = tokens.pop("special_tokens_mask").to(device).bool()
            encoder_inputs = {key: value.to(device) for key, value in tokens.items()}
            attention = encoder_inputs["attention_mask"].bool()
            content = attention & ~special
            require_content(content)
            # BERT receives the standard attention mask, which includes special tokens.
            hidden = bert(**encoder_inputs).last_hidden_state.detach()  # [B, L, D]
            batches.append(EmbeddingBatch(
                embeddings=hidden, attention_mask=attention, content_mask=content,
                labels=torch.tensor([row.label for row in rows], dtype=torch.long, device=device),
                example_ids=[row.example_id for row in rows], input_ids=encoder_inputs["input_ids"],
            ))
    return batches


def cache_splits(splits: dict[str, list[TextExample]], tokenizer, bert: nn.Module,
                 model_config: ModelConfig, train_config: TrainConfig) -> SplitBatches:
    # Reuse BERT across the splits and build each split cache independently.
    batches = SplitBatches(**{
        name: cache_split(splits[name], tokenizer, bert, model_config, train_config)
        for name in ("train", "validation", "test")
    })
    batches.validate()
    return batches
