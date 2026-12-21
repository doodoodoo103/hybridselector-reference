from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from config import TrainConfig
from data_contract import EmbeddingBatch, SplitBatches


@dataclass(frozen=True)
class Metrics:
    accuracy: float
    macro_f1: float


def train_one_epoch(model: nn.Module, train_batches: Sequence[EmbeddingBatch],
                    optimizer: torch.optim.Optimizer, config: TrainConfig) -> None:
    model.train()  # BERT is used during cache generation.
    for batch in train_batches:
        optimizer.zero_grad(set_to_none=True)
        output = model(batch)
        loss = F.cross_entropy(output.logits, batch.labels)
        weight = getattr(model, "lambda_entropy", 0.0)
        if output.selection is not None and weight:
            # A positive entropy weight sharpens the distribution at a fixed token budget k.
            loss = loss + weight * output.selection.token_entropy
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()


@torch.no_grad()
def evaluate(model: nn.Module, batches: Sequence[EmbeddingBatch]) -> Metrics:
    model.eval()  # Disable dropout, Gumbel noise, and sequential relaxation.
    if not batches:
        raise ValueError("Evaluation batches are empty.")
    confusion = None
    for batch in batches:
        logits = model(batch).logits
        classes = logits.size(-1)
        prediction = logits.argmax(dim=-1)
        counts = torch.bincount(classes * batch.labels + prediction, minlength=classes ** 2)
        counts = counts.reshape(classes, classes).cpu()  # [actual, predicted]
        confusion = counts if confusion is None else confusion + counts
    correct = confusion.diag()
    totals = confusion.sum(dim=0) + confusion.sum(dim=1)
    # Assign an F1 score of zero to classes with a zero denominator.
    f1 = 2 * correct / totals.clamp_min(1)
    return Metrics((correct.sum() / confusion.sum()).item(), f1.mean().item())


def fit_with_validation(model: nn.Module, train_batches: Sequence[EmbeddingBatch],
                        validation_batches: Sequence[EmbeddingBatch], config: TrainConfig) -> None:
    if config.max_epochs < 1 or config.patience < 1 or not train_batches:
        raise ValueError("Provide training batches and positive epoch and patience values.")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs)
    best_f1, stale_epochs = -1.0, 0
    best_state = None
    for _ in range(config.max_epochs):
        train_one_epoch(model, train_batches, optimizer, config)
        score = evaluate(model, validation_batches).macro_f1
        scheduler.step()
        if score > best_f1:
            best_f1 = score
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    model.load_state_dict(best_state)


def fit_and_test(factory: Callable[[int], nn.Module], seed: int, splits: SplitBatches,
                 config: TrainConfig) -> tuple[nn.Module, Metrics]:
    torch.manual_seed(seed)
    model = factory(seed).to(splits.train[0].embeddings.device)
    # Reset the training RNG after model initialization to align starting seeds across scorers.
    torch.manual_seed(seed)
    fit_with_validation(model, splits.train, splits.validation, config)
    return model, evaluate(model, splits.test)  # Evaluate the test split after checkpoint selection.
