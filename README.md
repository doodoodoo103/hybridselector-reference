# HybridSelector

HybridSelector selects tokens from frozen BERT embeddings before downstream text classification. The IMDB experiments compare classification accuracy and computation across selection and pooling methods, then isolate the effects of scorer architecture, sequential relaxation, Gumbel noise, and entropy regularization.

```text
Reviews → fixed splits → tokenizer → frozen BERT → cached embeddings
    ├─ Full-token → lightweight Transformer → classifier
    ├─ Mean pooling → MLP → classifier
    ├─ Random / FirstK / Fixed pooling → lightweight Transformer → classifier
    └─ Scorer → Top-K selection → lightweight Transformer → classifier
                  ├─ Training: Gumbel noise + sequential relaxation + STE
                  └─ Inference: deterministic Top-K gather
```

Token selection reduces downstream computation after BERT has produced the contextual embeddings. Cached inference starts with embeddings already on the target device. End-to-end timing also includes tokenization, BERT, and any required data transfers.

BERT receives an `attention_mask` that includes special tokens. All downstream comparisons, including Full-token, use a `content_mask` that excludes `[CLS]`, `[SEP]`, and padding. The maximum length of 128 includes special tokens. Selected tokens are restored to source order and retain the positional context encoded by BERT. The downstream Transformer uses PyTorch's post-norm configuration.

## Code layout

| File | Purpose |
| --- | --- |
| [data_contract.py](data_contract.py) | Batch shapes, masks, example IDs, and IMDB splits |
| [selection.py](selection.py) | Scoring, hard selection, and the straight-through gradient |
| [models.py](models.py) | Shared Transformer, pooling, and selection baselines |
| [training.py](training.py) | Training, validation, and checkpoint selection |
| [experiment_a_comparison.py](experiment_a_comparison.py) | Accuracy and compute comparison across seven models |
| [experiment_b_ablation.py](experiment_b_ablation.py) | Scorer and selection ablations |
| [efficiency.py](efficiency.py) | Analytical FLOPs and cached inference timing |
| [moe_extension.py](moe_extension.py) | Sparse top-2 expert routing and diagnostics |

Default settings are in [config.py](config.py). Cache generation is in [frozen_embeddings.py](frozen_embeddings.py). For equations and tensor shapes, see the [walkthrough](walkthrough.md).

## Experiment A · Accuracy and computation

Seven models share the same frozen BERT cache. Each seed selects a checkpoint by validation macro-F1 and evaluates it on the official test split. The comparison reports analytical FLOPs separately from optional timing. Scorer overhead and the quadratic attention term affect how reducing the input from 128 to 32 tokens changes total FLOPs.

| Model | Training loss |
| --- | --- |
| Full-token downstream | Cross-entropy |
| Mean+MLP | Cross-entropy |
| RandomSelector | Cross-entropy |
| FirstKSelector | Cross-entropy |
| FixedPoolingTransformer | Cross-entropy |
| AttentionTopK | Cross-entropy with scorer gradients through the selected continuous weights |
| HybridSelector | Cross-entropy + `lambda_entropy × token_entropy` |

## Experiment B · Scorer and selection ablation

The comparison uses an entropy coefficient of `0.001` except in the zero-entropy ablation. The MLP AttentionTopK and MLP No-Gumbel variants differ in both embedding weighting and the path by which task gradients reach the scorer.

| Variant | Task gradient to the scorer | Inference |
| --- | --- | --- |
| Linear + AttentionTopK | Selected soft weights | Top-K + rescaling |
| MLP + AttentionTopK | Selected soft weights | Top-K + rescaling |
| MLP + No-Gumbel RelaxedTopK | Sequential relaxation + STE | Top-K gather |
| Linear + Gumbel RelaxedTopK | Sequential relaxation of perturbed scores + STE | Top-K gather |
| MLP + Gumbel RelaxedTopK | Sequential relaxation of perturbed scores + STE | Top-K gather |
| MLP + Gumbel RelaxedTopK, `lambda_entropy=0` | Same task gradient with the entropy penalty disabled | Top-K gather |

Comparisons share the cache, batch order, token budget, downstream configuration, and training budget. Downstream weights are initialized first for each seed, and Gumbel sampling uses a dedicated generator. Selected positions and scores can be inspected as importance signals. The MoE module is an optional extension to the two IMDB comparisons.
