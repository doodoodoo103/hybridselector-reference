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
    selected_indices: Tensor     # [B, k], 원문 위치, 빈 슬롯은 -1
    selected_mask: Tensor        # [B, k], True: 실제 선택 토큰
    token_scores: Tensor         # [B, L], 본문 위에 정규화한 alpha
    token_entropy: Tensor        # scalar, 문서별 entropy의 평균


def sample_gumbel(reference: Tensor, generator: torch.Generator | None = None) -> Tensor:
    uniform = torch.rand(reference.shape, device=reference.device,
                         dtype=reference.dtype, generator=generator)
    eps = max(EPS, torch.finfo(uniform.dtype).eps)
    return -torch.log(-uniform.clamp(eps, 1 - eps).log())


def sequential_relaxed_topk(log_scores: Tensor, count: int, temperature: float) -> Tensor:
    """Eq. 9–11의 순차 완화. [L]에서 [count, L]의 선택 행을 만든다."""
    running = log_scores
    rows = []
    for _ in range(count):
        row = (running / temperature).softmax(dim=-1)
        rows.append(row)
        # 누적 갱신으로 이미 큰 질량을 받은 위치를 억제한다.
        # Masked -inf는 그대로 유지된다. 연속 행의 열 합이 1 이하일 보장은 없다.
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
            raise ValueError("토큰 예산과 temperature는 양수여야 합니다.")
        self.config = config
        self.variant = variant
        self.seed = seed
        self.generator: torch.Generator | None = None
        # Eq. 3. Scorer는 각 contextual token에서 점수 하나를 만든다.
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
            raw = raw.float()  # epsilon과 softmax를 저정밀 underflow로부터 보호한다.
        raw = raw.masked_fill(~content, -torch.inf)
        alpha = raw.softmax(dim=-1)
        entropy = -(alpha * (alpha + EPS).log()).sum(dim=-1).mean()

        use_relaxation = self.training and self.variant.selection_kind == "relaxed"
        scores = raw
        if use_relaxation:
            # Eq. 6–8. No-Gumbel은 이 경로에서 g=0만 적용한다.
            scores = (alpha + EPS).log()
            if self.variant.use_gumbel:
                if self.generator is None or self.generator.device != raw.device:
                    self.generator = torch.Generator(device=raw.device).manual_seed(self.seed)
                scores = scores + sample_gumbel(scores, self.generator)
            scores = scores.masked_fill(~content, -torch.inf)

        values, indices, masks = [], [], []
        for h, score, raw_row, valid in zip(hidden, scores, raw, content):
            count = min(budget, int(valid.sum()))
            # Top-k의 순위는 양수 temperature로 나눠도 같다.
            index = score.topk(count, sorted=True).indices
            ordered_index, permutation = index.sort()
            if use_relaxation:
                hard = F.one_hot(index, num_classes=h.size(0)).to(score.dtype)
                soft = sequential_relaxed_topk(score, count, self.config.token_temperature)
                # 두 행렬의 행을 함께 옮겨 원문 위치와 backward 행을 맞춘다.
                hard, soft = hard[permutation], soft[permutation]
                straight_through = soft + (hard - soft).detach()  # Eq. 12–13
                # Forward는 hard, backward는 soft. H가 고정되어도 scorer로 미분된다.
                selected = straight_through.to(h.dtype) @ h
            else:
                # Hybrid 추론은 원문 순서 gather만 쓴다. Index로는 미분되지 않는다.
                selected = h[ordered_index]
                if self.variant.selection_kind == "attention":
                    # 선택 alpha를 다시 정규화하는 것과 동치인 안정적인 계산이다.
                    weights = raw_row[ordered_index].softmax(dim=-1)
                    selected = selected * weights.to(h.dtype).unsqueeze(-1)

            padded, mask = pad_selected(selected, budget)
            values.append(padded)
            indices.append(F.pad(ordered_index, (0, budget - count), value=-1))
            masks.append(mask)

        return SelectionOutput(torch.stack(values), torch.stack(indices), torch.stack(masks),
                               alpha, entropy)
