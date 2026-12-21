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
    routing_probabilities: Tensor   # [B, 4], soft probabilities before top-2 selection


class HybridSelectorMoE(nn.Module):
    def __init__(self, config: ModelConfig, expert_temperature: float = 1.0, seed: int = 13):
        super().__init__()
        if expert_temperature <= 0:
            raise ValueError("Expert temperature must be positive.")
        self.expert_temperature = expert_temperature  # tau_exp, separate from the token temperature tau_tok
        variant = SelectionConfig("mlp", "relaxed", True, config.lambda_entropy)
        self.selector = TokenSelector(config, variant, seed)
        self.router = nn.Sequential(nn.Linear(config.embedding_dim, config.d_model), nn.GELU(),
                                    nn.Linear(config.d_model, NUM_EXPERTS))
        expert_config = replace(config, num_layers=2)
        # Each expert has its own input projection.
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
        # Renormalize gamma over the selected experts. tau_exp also affects the inference weights.
        weights = (top_values / self.expert_temperature).softmax(dim=-1)

        combined = hidden.new_zeros((hidden.size(0), self.head.in_features))
        for expert_id, expert in enumerate(self.experts):
            # Each expert processes only its assigned inputs.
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
    # f_i comes from hard assignments. The load-balancing gradient flows through p_i.
    # L_lb equals 1 when both distributions are uniform.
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
        """Return hard usage, mean soft probabilities, entropy, and normalized entropy."""
        if self.sample_count == 0:
            raise ValueError("Routing diagnostics require at least one evaluated input.")
        usage = self.assignment_counts / (self.sample_count * TOP_EXPERTS)
        mean_prob = self.probability_sum / self.sample_count
        entropy = -(mean_prob * (mean_prob + EPS).log()).sum().item()
        return usage, mean_prob, entropy, entropy / log(NUM_EXPERTS)
