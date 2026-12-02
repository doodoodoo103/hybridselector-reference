from dataclasses import dataclass, replace
from math import log

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from config import ModelConfig, SelectionConfig
from data_contract import EmbeddingBatch
from models import LightweightEncoder, masked_mean
from selection import EPS, SelectionOutput, TokenSelector, sample_gumbel

NUM_EXPERTS, TOP_EXPERTS = 4, 2


@dataclass
class MoEOutput:
    logits: Tensor                  # [B, C]
    selection: SelectionOutput
    expert_indices: Tensor          # [B, 2]
    routing_probabilities: Tensor   # [B, 4], top-2 이전 soft 확률


class HybridSelectorMoE(nn.Module):
    def __init__(self, config: ModelConfig, expert_temperature: float = 1.0, seed: int = 13):
        super().__init__()
        if expert_temperature <= 0:
            raise ValueError("expert temperature는 양수여야 합니다.")
        self.expert_temperature = expert_temperature  # tau_exp, token selector의 tau_tok과 별개
        variant = SelectionConfig("mlp", "relaxed", True, config.lambda_entropy)
        self.selector = TokenSelector(config, variant, seed)
        self.router = nn.Sequential(nn.Linear(config.embedding_dim, config.d_model), nn.GELU(),
                                    nn.Linear(config.d_model, NUM_EXPERTS))
        expert_config = replace(config, num_layers=2)
        # 예시에서는 각 expert가 자체 input projection을 갖는다.
        self.experts = nn.ModuleList(LightweightEncoder(expert_config) for _ in range(NUM_EXPERTS))
        self.head = nn.Linear(config.d_model, config.num_classes)

    def forward(self, batch: EmbeddingBatch) -> MoEOutput:
        selection = self.selector(batch.embeddings, batch.content_mask)
        hidden, valid = selection.selected_embeddings, selection.selected_mask
        routing_logits = self.router(masked_mean(hidden, valid))  # [B, 4]
        if self.training:
            routing_logits = routing_logits + sample_gumbel(routing_logits)
        probabilities = (routing_logits / self.expert_temperature).softmax(dim=-1)
        top_values, top_experts = routing_logits.topk(TOP_EXPERTS, dim=-1)
        # 선택된 gamma만 다시 정규화한 값. 추론에서도 tau_exp가 이 가중치에 관여한다.
        weights = (top_values / self.expert_temperature).softmax(dim=-1)

        combined = hidden.new_zeros((hidden.size(0), self.head.in_features))
        for expert_id, expert in enumerate(self.experts):
            # 각 expert는 자신에게 배정된 문서만 처리한다.
            sample, slot = (top_experts == expert_id).nonzero(as_tuple=True)
            if sample.numel() == 0:
                continue
            summaries = expert(hidden[sample], valid[sample])
            contribution = summaries * weights[sample, slot].to(summaries.dtype).unsqueeze(-1)
            combined = combined.index_add(0, sample, contribution.to(combined.dtype))
        return MoEOutput(self.head(combined), selection, top_experts, probabilities)


def moe_loss(output: MoEOutput, labels: Tensor, lambda_entropy: float = 1e-3,
             lambda_lb: float = 0.01) -> Tensor:
    counts = torch.bincount(output.expert_indices.flatten(), minlength=NUM_EXPERTS)
    hard_usage = counts / output.expert_indices.numel()
    mean_prob = output.routing_probabilities.mean(dim=0)
    # f_i는 hard assignment에서 오고 load-balancing gradient는 p_i로 흐른다.
    # 둘 다 균등할 때 L_lb는 1이다.
    balance = NUM_EXPERTS * (hard_usage * mean_prob).sum()
    return (F.cross_entropy(output.logits, labels) + lambda_entropy * output.selection.token_entropy
            + lambda_lb * balance)


class RoutingDiagnostics:
    def __init__(self):
        self.assignment_counts = torch.zeros(NUM_EXPERTS, dtype=torch.long)
        self.probability_sum = torch.zeros(NUM_EXPERTS, dtype=torch.float64)
        self.sample_count = 0

    @torch.no_grad()
    def update(self, output: MoEOutput) -> None:
        self.assignment_counts += torch.bincount(output.expert_indices.flatten(),
                                                 minlength=NUM_EXPERTS).cpu()
        self.probability_sum += output.routing_probabilities.sum(dim=0, dtype=torch.float64).cpu()
        self.sample_count += output.expert_indices.size(0)

    def summarize(self) -> tuple[Tensor, Tensor, float, float]:
        """전체 평가 집합의 (hard usage, 평균 soft 확률, entropy, 정규화 entropy)."""
        if self.sample_count == 0:
            raise ValueError("라우팅 진단에는 평가한 문서가 필요합니다.")
        usage = self.assignment_counts / (self.sample_count * TOP_EXPERTS)
        mean_prob = self.probability_sum / self.sample_count
        entropy = -(mean_prob * (mean_prob + EPS).log()).sum().item()
        return usage, mean_prob, entropy, entropy / log(NUM_EXPERTS)
