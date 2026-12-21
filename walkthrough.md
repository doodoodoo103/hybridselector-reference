# HybridSelector walkthrough

## Frozen embeddings and IMDB splits

`cache_split` disables BERT parameter gradients and dropout, then detaches `last_hidden_state`. Each downstream model receives the same contextual representations. The split procedure stratifies the official 25,000-review IMDB training partition into 20,000 training and 5,000 validation reviews with seed `20260721`. The official 25,000-review test partition is used for final evaluation. IDs take the form `partition:index`. The exact split also depends on source ordering and the splitting implementation.

## Downstream computation

The input projection, self-attention, and feed-forward layers process a sequence of length `k` after selection. The analytical estimate in `efficiency.py` adds the classifier to the five terms in Eq. 20, covering the scorer, input projection, attention projections, quadratic attention, and feed-forward layers. It counts two FLOPs per multiply-accumulate at nominal padded shapes. Valid-length FLOPs require a separate analysis of the dense operations actually performed.

Matrix FLOPs exclude softmax, bias, LayerNorm, GELU, dropout, masking, sorting, top-k, gathering, and transfers. They also exclude Mean+MLP averaging, fixed-window averaging, AttentionTopK rescaling, and random sampling. Optional cached wall-clock timing captures operations inside the downstream forward pass. Timing starts after the embeddings are on the target device and warmup has completed. CUDA events can measure a different portion of elapsed time.

## Scoring and hard selection

The scorer in Eq. 3 produces one raw score per token. A masked softmax yields `alpha` over content positions. During Gumbel training, Eqs. 6–8 obtain integer Top-K indices from `log(alpha + eps) + g`. Gathering with those indices alone provides no gradient from the task loss to the scorer. AttentionTopK instead allows gradients through the selected continuous weights by renormalizing them and multiplying them into the selected embeddings.

## Sequential relaxation and STE

In Eqs. 9–11, `sequential_relaxed_topk` computes a softmax over the running scores divided by `tau`, then adds `log(clamp(1 - q_r))` to those scores. Repeating this cumulative update produces `Q_soft`. The one-hot representation of the hard Top-K indices gives `Q_hard`. Both matrices have shape `[k_i, L]`.

The straight-through estimator in Eqs. 12–13 uses `Q_ST = Q_soft + (Q_hard - Q_soft).detach()`. Its forward value comes from `Q_hard`, and its backward gradient comes from `Q_soft`. The product `Q_ST @ H` connects the classifier loss to the scorer even when `H` is frozen. Each relaxed row is a distribution, and the mass in a column can exceed one. Minimizing the positive entropy penalty sharpens `alpha` at a fixed budget `k`.

## Temperature, inference, and source order

Dividing scores by a positive `tau` preserves their ranking while changing the softness of each relaxation step and the surrogate gradient. Training holds `tau` fixed within each run. Evaluation disables dropout, Gumbel noise, and sequential relaxation, and gathers by deterministic Top-K on the raw scores.

Both selection matrices are reordered by the original positions of the hard-selected tokens. This keeps embeddings aligned with their indices and passes tokens to the downstream Transformer in source order. BERT embeddings already encode positional context.

## Short inputs

This example uses `B=1, L=8, D=4, k=3` and has two content tokens.

| Source position | Token | `attention_mask` | `content_mask` | Raw score |
| ---: | --- | --- | --- | ---: |
| 0 | `[CLS]` | True | False | |
| 1 | really | True | True | 0.4 |
| 2 | good | True | True | 1.9 |
| 3 | `[SEP]` | True | False | |
| 4 | `[PAD]` | False | False | |
| 5 | `[PAD]` | False | False | |
| 6 | `[PAD]` | False | False | |
| 7 | `[PAD]` | False | False | |

Inference reorders the ranked positions `[2, 1]` to `[1, 2]`. The output is padded to shape `[1, 3, 4]` with a trailing zero vector. The gather uses only valid indices, after which padding yields `selected_indices=[[1, 2, -1]]` and `selected_mask=[[True, True, False]]`. The final slot is masked out of Transformer attention and mean pooling. The pooling denominator is two. Inputs with no content tokens raise a `ValueError`.

## Experiment comparisons

Experiment A compares classification accuracy and downstream cost on the same embeddings. Mean pooling with a small MLP can meet a given accuracy target at lower cost. Experiment B compares linear and MLP scorers, adds Gumbel noise to the same sequential relaxation, and varies the entropy penalty. Comparing MLP AttentionTopK with MLP No-Gumbel also changes the embedding weights and gradient path.

Each run restores the checkpoint with the highest validation macro-F1 before final test evaluation. Macro-F1 averages per-class F1 scores, assigning zero when a class has a zero denominator. To verify the original experimental estimates or statistical tests, use the original split indices, checkpoints, per-example predictions, and testing procedure.

## Optional mixture of experts

The router takes the masked mean of the selected embeddings and assigns each input to two of four experts. Training adds Gumbel noise. Evaluation selects experts deterministically from raw logits. In both modes, `tau_exp` affects the mixing weights. Each expert processes its assigned inputs using its own projection and two-layer Transformer.

Hard usage is the proportion of all top-2 assignments sent to an expert. For normalized routing entropy, aggregate soft probabilities across all inputs, compute the entropy of their mean, and divide by `log(4)`. A parameter-matched dense comparison would help distinguish routing effects from the effects of added capacity.
