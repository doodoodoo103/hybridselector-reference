from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import ModelConfig, SelectionConfig
from data_contract import require_content

EPS = 1e-8


@dataclass
class SelectionOutput:
    selected_embeddings: Tensor  # [B, k, D]
    selected_indices: Tensor     # [B, k], original positions, with -1 for padding
    selected_mask: Tensor        # [B, k], True for selected content tokens
    token_scores: Tensor         # [B, L], alpha normalized over content positions
    token_entropy: Tensor        # Scalar, mean of the per-input entropies


def sample_gumbel(reference: Tensor, generator: torch.Generator | None = None) -> Tensor:
    uniform = torch.rand(reference.shape, device=reference.device,
                         dtype=reference.dtype, generator=generator)
    eps = max(EPS, torch.finfo(uniform.dtype).eps)
    return -torch.log(-uniform.clamp(eps, 1 - eps).log())


def sequential_relaxed_topk(log_scores: Tensor, count: int, temperature: float) -> Tensor:
    """Apply the sequential relaxation in Eqs. 9–11 to obtain [count, L] selection rows."""
    running = log_scores
    rows = []
    for _ in range(count):
        row = (running / temperature).softmax(dim=-1)
        rows.append(row)
        # The cumulative update suppresses positions that already received high probability mass.
        # Masked scores stay at -inf. A column can accumulate more than one unit of mass.
        running = running + (1 - row).clamp_min(EPS).log()
    return torch.stack(rows)


def pad_selected(rows: Tensor, budget: int) -> tuple[Tensor, Tensor]:
    count = rows.size(0)
    padded = F.pad(rows, (0, 0, 0, budget - count))
    mask = torch.arange(budget, device=rows.device) < count
    return padded, mask


class TokenSelector(nn.Module):
    def __init__(self, config: ModelConfig, variant: SelectionConfig, seed: int = 13):
        super().__init__()
        if config.token_budget < 1 or config.token_temperature <= 0:
            raise ValueError("Token budget and temperature must be positive.")
        self.config = config
        self.variant = variant
        self.seed = seed
        self.generator: torch.Generator | None = None
        # Eq. 3 assigns one score to each contextual token embedding.
        if variant.scorer_kind == "mlp":
            self.scorer = nn.Sequential(
                nn.Linear(config.embedding_dim, config.scorer_hidden_dim), nn.GELU(),
                nn.Dropout(config.dropout), nn.Linear(config.scorer_hidden_dim, 1),
            )
        else:
            self.scorer = nn.Linear(config.embedding_dim, 1)

    def forward(self, hidden: Tensor, content: Tensor) -> SelectionOutput:
        require_content(content)
        budget = self.config.token_budget
        raw = self.scorer(hidden).squeeze(-1)  # [B, L]
        if raw.dtype in (torch.float16, torch.bfloat16):
            raw = raw.float()  # Use float32 for epsilon and softmax in low-precision runs.
        raw = raw.masked_fill(~content, -torch.inf)
        alpha = raw.softmax(dim=-1)
        entropy = -(alpha * (alpha + EPS).log()).sum(dim=-1).mean()

        use_relaxation = self.training and self.variant.selection_kind == "relaxed"
        scores = raw
        if use_relaxation:
            # Eqs. 6–8. The No-Gumbel variant sets g to zero.
            scores = (alpha + EPS).log()
            if self.variant.use_gumbel:
                if self.generator is None or self.generator.device != raw.device:
                    self.generator = torch.Generator(device=raw.device).manual_seed(self.seed)
                scores = scores + sample_gumbel(scores, self.generator)
            scores = scores.masked_fill(~content, -torch.inf)

        values, indices, masks = [], [], []
        for h, score, raw_row, valid in zip(hidden, scores, raw, content):
            count = min(budget, int(valid.sum()))
            # Dividing by a positive temperature preserves the score ranking.
            index = score.topk(count, sorted=True).indices
            ordered_index, permutation = index.sort()
            if use_relaxation:
                hard = F.one_hot(index, num_classes=h.size(0)).to(score.dtype)
                soft = sequential_relaxed_topk(score, count, self.config.token_temperature)
                # Reorder both matrices together to align the backward rows with source positions.
                hard, soft = hard[permutation], soft[permutation]
                straight_through = soft + (hard - soft).detach()  # Eq. 12–13
                # The forward pass uses hard rows. The soft rows carry gradients to the scorer.
                selected = straight_through.to(h.dtype) @ h
            else:
                # HybridSelector gathers in source order at inference. The indices are discrete.
                selected = h[ordered_index]
                if self.variant.selection_kind == "attention":
                    # Softmax on the selected logits is equivalent to renormalizing the selected alpha values.
                    weights = raw_row[ordered_index].softmax(dim=-1)
                    selected = selected * weights.to(h.dtype).unsqueeze(-1)

            padded, mask = pad_selected(selected, budget)
            values.append(padded)
            indices.append(F.pad(ordered_index, (0, budget - count), value=-1))
            masks.append(mask)

        return SelectionOutput(torch.stack(values), torch.stack(indices), torch.stack(masks),
                               alpha, entropy)
