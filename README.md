# HybridSelector 독자용 참고 코드

이 자료는 *HybridSelector: Differentiable Token Selection for Efficient Text Classification with Frozen Transformer Embeddings*의 구조와 IMDB에서 두 가지 핵심 실험을 구성하는 방법을 설명합니다. 제공 범위는 동결된 contextual embeddings 위에서 미분 가능한 토큰 선택을 이해하기 위한 코드와 해설입니다. 원 실험의 checkpoint, split indices, 예시별 예측과 재현용 벤치마크는 제공 범위 밖에 있습니다.

```text
리뷰 원문 → 고정 split → tokenizer
    ↓
Frozen BERT (gradient 및 dropout 비활성화)
    ↓ H [B, L, 768], content_mask [B, L]
split별 캐시를 여러 downstream 모델이 공유
    ├─ Full-token → lightweight Transformer → classifier
    ├─ Mean pooling → MLP → classifier
    ├─ Random / FirstK / Fixed pooling → lightweight Transformer → classifier
    └─ Scorer → Top-K selection → lightweight Transformer → classifier
                  ├─ 학습: Gumbel + 순차 완화 + STE
                  └─ 추론: 결정적 Top-K gather
```

토큰 선택은 BERT의 contextual representation을 만든 뒤에 이루어지며, 절약되는 계산은 downstream 쪽입니다. Cached inference는 캐시가 장치에 준비된 시점부터 측정합니다. Online end-to-end 비용에는 토크나이저, BERT 실행 및 필요한 데이터 이동도 포함됩니다.

BERT에는 special token을 포함하는 `attention_mask`를 전달합니다. 이 예시에서 Full-token을 포함한 모든 frozen downstream 비교 모델은 `[CLS]`, `[SEP]`, PAD를 뺀 `content_mask`를 공유합니다. 최대 길이 128은 special token을 포함하며, frozen 예시에서는 tokenizer의 일반 truncation을 사용합니다. 선택 후에는 원문 순서를 복원하고 BERT가 반영한 위치 문맥을 사용합니다. Transformer는 PyTorch의 post-norm 구성을 사용합니다.

## 읽는 순서

| 순서 | 파일 | 먼저 볼 함수 또는 클래스와 질문 |
| --- | --- | --- |
| 1 | [data_contract.py](data_contract.py) | `EmbeddingBatch`, `split_imdb`에서 어떤 마스크와 ID를 넘기고 학습, 검증, 테스트를 어떻게 분리하는가? |
| 2 | [selection.py](selection.py) | `TokenSelector.forward`와 `sequential_relaxed_topk`에서 hard 선택과 scorer gradient를 어떻게 함께 얻는가? |
| 3 | [models.py](models.py) | `LightweightEncoder`에서 입력 길이가 달라도 무엇을 공유하며 각 대안은 본문을 어떻게 줄이는가? |
| 4 | [training.py](training.py) | `train_one_epoch`, `fit_with_validation`, `evaluate`에서 손실과 best checkpoint를 어떻게 정하는가? |
| 5 | [experiment_a_comparison.py](experiment_a_comparison.py) | `build_comparison_models`에서 같은 cached H를 쓰는 일곱 모델을 어떻게 비교하는가? |
| 6 | [experiment_b_ablation.py](experiment_b_ablation.py) | `build_ablation_variants`에서 scorer와 선택 방식의 효과를 비교하려면 어떤 조건을 맞춰야 하는가? |
| 7 | [efficiency.py](efficiency.py) | `compute_flops`, `time_cached_batch`에서 무엇을 세고 어디부터 시간을 재는가? |
| 8 | [moe_extension.py](moe_extension.py) | `HybridSelectorMoE.forward`, `RoutingDiagnostics`에서 top-2 dispatch와 usage를 어떻게 계산하는가? |

기본 설정은 [config.py](config.py)에, split별 캐시를 생성하는 `cache_split`은 [frozen_embeddings.py](frozen_embeddings.py)에 있습니다. 입력 하나의 shape과 수식을 따라가려면 [walkthrough.md](walkthrough.md)를 함께 읽으세요.

## 두 가지 실험

**실험 A · 정확도와 계산 비용.** 같은 IMDB frozen BERT 캐시에서 학습 선택이 Full-token downstream 대비 정확도를 얼마나 보존하며 계산을 줄이는지, pooling과 고정 선택 대비 어떤 절충을 제공하는지 살펴봅니다. 각 모델은 seed마다 검증 macro-F1로 epoch를 선택한 뒤 official test에서 평가합니다. Analytical FLOPs와 선택적 실측 시간은 별도 필드입니다. 토큰이 128개에서 32개로 줄어도 scorer와 고정 비용, 길이의 제곱에 비례하는 attention 항 때문에 전체 FLOPs 변화율은 75%와 다릅니다. Mean+MLP는 정확도 요구를 충족할 때 더 저렴한 선택이 될 수 있습니다. Random이나 FirstK의 점수 차이에서 원인을 추론하려면 별도 분석이 필요합니다.

| 실험 A 모델 | 학습 손실 |
| --- | --- |
| Full-token downstream | Cross-entropy |
| Mean+MLP | Cross-entropy |
| RandomSelector | Cross-entropy |
| FirstKSelector | Cross-entropy |
| FixedPoolingTransformer | Cross-entropy |
| AttentionTopK | Cross-entropy, 선택된 연속 가중치를 통해 scorer 학습 |
| HybridSelector | Cross-entropy + `lambda_entropy × token_entropy` |

**실험 B · Scorer와 선택 방식.** Linear/MLP, AttentionTopK, 순차 완화의 유무와 Gumbel의 추가 효과를 맞춘 설정에서 비교합니다. 비교 간 entropy 계수는 기본 `0.001`이고, 마지막 행만 `0`입니다. MLP AttentionTopK와 MLP No-Gumbel은 선택 후 임베딩 rescaling과 task gradient 경로가 함께 달라집니다.

| 실험 B 조합 | 학습에서 scorer로 가는 task gradient | 추론 경로 |
| --- | --- | --- |
| Linear + AttentionTopK | 선택된 soft weights | Top-K + rescaling |
| MLP + AttentionTopK | 선택된 soft weights | Top-K + rescaling |
| MLP + No-Gumbel RelaxedTopK | 순차 완화 + STE | Top-K gather |
| Linear + Gumbel RelaxedTopK | Gumbel 점수의 순차 완화 + STE | Top-K gather |
| MLP + Gumbel RelaxedTopK | Gumbel 점수의 순차 완화 + STE | Top-K gather |
| MLP + Gumbel RelaxedTopK, λsp=0 | 동일한 순차 완화 + STE, entropy 항 제거 | Top-K gather |

모든 비교에서 캐시와 배치 순서, token budget, downstream 설정, 학습 예산을 공유합니다. 같은 seed에서 downstream부터 초기화하고, scorer 구조가 달라도 학습 RNG의 시작점을 맞춥니다. Gumbel 샘플링은 별도 generator를 사용합니다. MoE는 두 실험과 별도로 읽는 선택적 확장입니다.

학습 및 측정 결과 표는 비어 있습니다. 선택 위치와 점수는 살펴볼 수 있는 중요도 신호이며, 사람의 설명과 일치하는지 또는 어떤 토큰이 예측의 원인인지는 별도의 검증 문제입니다.
