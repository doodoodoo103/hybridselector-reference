# 입력 하나로 따라가는 HybridSelector

## 1. BERT를 왜 동결하는가?

`cache_split`은 BERT에서 parameter gradient와 dropout을 끈 뒤 `last_hidden_state`를 `detach()`합니다. 각 downstream 모델은 같은 contextual representation을 받아 선택 방법과 분류기를 비교할 수 있습니다. 예시 분할은 IMDB official train 25,000개를 seed `20260721`로 층화해 train 20,000개와 validation 5,000개로 나눕니다. Official test 25,000개는 최종 평가에만 쓰입니다. ID는 `partition:index`이며, 각 split의 ID는 서로 겹치지 않습니다. 동일한 seed를 적어도 데이터 순서와 분할 구현에 따라 실제 split은 달라질 수 있습니다.

## 2. 모든 임베딩을 만든 후 일부를 남기면 무엇을 절약하는가?

입력 projection, downstream self-attention과 FFN이 처리하는 길이를 `L`에서 `k`로 줄입니다. `efficiency.py`는 Eq. 20의 scorer, 입력 projection, attention projections, quadratic attention, FFN에 분류기 항을 추가합니다. 문서별로 padding을 포함한 nominal dense shape를 기준으로 1 MAC을 2 FLOPs로 환산합니다. 실제 유효 길이 기반 분석은 별도이며, 마스크만으로 dense kernel의 계산량이 줄어들지는 않습니다.

Matrix FLOPs 집계에는 softmax, bias, LayerNorm, GELU, dropout, mask, sorting, top-k, gather, 데이터 이동이 제외됩니다. Mean+MLP의 평균, FixedPooling의 구간 평균, AttentionTopK의 rescaling, Random의 샘플링도 제외됩니다. 선택적 cached wall-clock 측정에는 이러한 downstream 작업이 포함됩니다. 측정은 H가 장치에 준비된 뒤 warm-up을 거쳐 시작하며, CUDA event로 잰 장치 시간과 범위가 다를 수 있습니다.

## 3. Hard Top-K만으로 scorer에 task gradient를 줄 수 없는 이유는?

Eq. 3의 scorer는 토큰별 raw score를 만들고 본문 위치에서만 softmax로 `alpha`를 구합니다. 학습 경로의 Eq. 6–8은 `log(alpha + eps) + g`에서 hard Top-K의 정수 인덱스를 얻습니다. 그 인덱스로 H를 gather하는 연산만 쓰면 분류 손실이 scorer 점수로 이어지는 미분 경로가 없습니다. AttentionTopK는 선택된 `alpha`를 합이 1이 되도록 다시 정규화해 선택 임베딩에 곱하므로 이 연속 가중치로 gradient가 흐릅니다.

## 4. STE의 forward와 backward에서는 각각 무엇을 쓰는가?

Eq. 9–11의 `sequential_relaxed_topk`는 매 단계 점수를 `tau`로 나누어 softmax 한 뒤, 이전 점수에 `log(clamp(1 - q_r))`를 더합니다. 이 누적 갱신을 선택 슬롯 수만큼 반복한 행렬이 `Q_soft`입니다. 같은 점수의 hard Top-K를 one-hot으로 바꾼 행렬이 `Q_hard`입니다. 둘 다 `[k_i, L]`입니다.

Eq. 12–13의 `Q_ST = Q_soft + (Q_hard - Q_soft).detach()`는 forward에서 `Q_hard`의 값을 사용하고 backward에서 `Q_soft`의 미분을 사용합니다. `Q_ST @ H`의 출력이 classifier까지 연결되므로 H가 동결되어 있어도 task gradient가 scorer에 도달합니다. 완화 행은 각자 확률분포이며, 열의 합이 1 이하여야 할 제약은 없습니다. 양수 entropy 항을 최소화하면 `alpha`가 날카로워지는 방향으로 작용하며, 예산 `k`는 고정됩니다.

## 5. Temperature는 hard 순위를 유지하면서 학습을 어떻게 바꾸는가?

양수 `tau`로 나누어도 hard 순위는 그대로입니다. 순차 softmax의 날카로움과 억제 갱신, 따라서 scorer가 받는 surrogate gradient는 바뀝니다. Train에서는 설정한 `tau`를 run 내내 유지합니다. Eval에서는 dropout과 Gumbel을 끄고 raw score의 결정적 Top-K를 gather합니다. RelaxedTopK와 STE는 학습에서만 계산하며, 학습 때 고른 `tau`의 영향은 학습된 parameter를 통해 남을 수 있습니다.

## 6. 원문 순서를 왜 복원하는가?

`Q_hard`와 `Q_soft`의 행을 hard 인덱스가 가리키는 원문 위치의 오름차순으로 함께 옮깁니다. 그러면 선택 인덱스와 임베딩의 대응이 유지되고, 토큰이 입력에서 나타난 순서대로 downstream에 전달됩니다. H에는 이미 BERT가 반영한 원문 위치 문맥이 들어 있습니다.

## 7. 짧은 문서는 어떻게 표현하는가?

다음은 `B=1, L=8, D=4, k=3`인 shape 설명용 예시입니다. 본문에 점수가 두 개만 있는 상황을 보여 줍니다.

| 원문 위치 | 토큰 | `attention_mask` | `content_mask` | 설명용 raw score |
| ---: | --- | --- | --- | ---: |
| 0 | `[CLS]` | True | False | — |
| 1 | 정말 | True | True | 0.4 |
| 2 | 좋다 | True | True | 1.9 |
| 3 | `[SEP]` | True | False | — |
| 4 | `[PAD]` | False | False | — |
| 5 | `[PAD]` | False | False | — |
| 6 | `[PAD]` | False | False | — |
| 7 | `[PAD]` | False | False | — |

추론에서 순위 `[2, 1]`은 원문 순서 `[1, 2]`로 바뀝니다. 출력 크기를 `[1, 3, 4]`로 맞추려고 마지막에 영벡터를 붙입니다. `selected_indices=[[1, 2, -1]]`, `selected_mask=[[True, True, False]]`입니다. `-1`은 gather를 마친 다음 추가합니다. Transformer에서는 유효 마스크를 뒤집어 마지막 슬롯을 key에서 제외합니다. Mean pooling의 분모는 2입니다. 본문 위치가 하나도 없는 문서는 `ValueError`로 처리합니다.

## 8. 두 실험은 각각 어떤 질문에 답하는가?

실험 A는 동일 H에서 분류 성능과 downstream 계산량 사이의 절충을 비교합니다. 실험 B에서 Linear↔MLP는 scorer 용량, MLP No-Gumbel↔Gumbel은 같은 순차 완화에서 noise의 효과, 기본↔`λsp=0`은 entropy의 영향을 살펴봅니다. MLP AttentionTopK↔No-Gumbel에서는 embedding weighting과 학습 경로가 함께 바뀝니다. 매 run에서 validation macro-F1가 가장 높은 epoch의 상태를 복원한 뒤 test를 한 번 평가합니다. Accuracy는 정분류 비율이며 macro-F1는 클래스별 F1의 평균입니다. F1의 분모가 0인 클래스는 0으로 포함합니다.

## 9. Pooling은 언제 실용적인가?

Frozen token 평균과 작은 MLP만으로 필요한 정확도에 도달하는 작업에서는 scorer, 정렬, downstream Transformer에 드는 비용을 줄일 수 있습니다. 선택 모델을 쓸지 판단하려면 같은 캐시에서 얻은 정확도 이득과 추가 비용을 함께 봅니다.

## 10. 이 코드로 원 실험의 수치와 검정을 확인할 수 있는가?

이 코드는 수식과 실험 절차를 읽기 위한 참고 자료입니다. 원 실험 수치와 통계 검정을 확인하려면 해당 실험의 분할, checkpoint, 예시별 예측과 검정 절차가 필요합니다. 여기에 IMDB 실험 결과나 latency 측정값은 기록되어 있지 않습니다.

## 선택적 MoE 확장

`moe_extension.py`는 선택된 토큰의 masked mean을 router에 넣고, 문서마다 expert 4개 중 2개를 고릅니다. 학습에서는 Gumbel 잡음을 더하고 추론에서는 raw logit으로 결정적으로 선택합니다. `tau_exp`는 두 경로 모두에서 선택된 expert의 혼합 가중치에 관여합니다. 각 expert는 자신의 2층 Transformer와 입력 projection으로 자신에게 배정된 문서만 처리합니다. 집계 시 hard usage는 전체 top-2 할당 중 expert의 비중입니다. 정규화 entropy는 데이터셋 전체의 soft 확률 합을 문서 수로 나눈 분포에서 계산하며, 배치별 entropy의 단순 평균과 다른 값입니다. 같은 parameter 수의 dense control이 있어야 추가 용량의 효과와 routing 효과를 분리할 수 있습니다.
