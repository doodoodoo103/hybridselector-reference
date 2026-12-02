from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random

from torch import Tensor


@dataclass
class EmbeddingBatch:
    embeddings: Tensor       # [B, L, D], 고정 BERT 출력, requires_grad=False
    attention_mask: Tensor   # [B, L], True: BERT에 들어가는 PAD 이외 위치
    content_mask: Tensor     # [B, L], True: downstream에서 쓸 본문 위치
    labels: Tensor           # [B], int64
    example_ids: list[str]   # official partition과 원래 index를 담은 ID
    input_ids: Tensor | None = None  # [B, L], 선택 토큰 확인용


@dataclass
class SplitBatches:
    # 각 항목은 epoch 및 모델마다 다시 순회할 수 있는 배치 목록이다.
    # 비교 함수에는 동일한 순서와 장치에 준비된 캐시를 전달한다.
    train: Sequence[EmbeddingBatch]
    validation: Sequence[EmbeddingBatch]
    test: Sequence[EmbeddingBatch]

    def validate(self) -> None:
        seen: set[str] = set()
        for batches in (self.train, self.validation, self.test):
            ids = [example_id for batch in batches for example_id in batch.example_ids]
            if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError("각 split에 예시가 있어야 하며 ID는 전체에서 고유해야 합니다.")
            seen.update(ids)


@dataclass(frozen=True)
class TextExample:
    example_id: str
    text: str
    label: int


def split_imdb(load_public_texts: Callable[[str], Sequence[tuple[str, int]]],
               seed: int = 20260721) -> dict[str, list[TextExample]]:
    """어댑터는 official partition의 원래 순서로 (리뷰, 0/1 레이블)을 제공한다."""
    official = {
        partition: [TextExample(f"{partition}:{index}", text, label)
                    for index, (text, label) in enumerate(load_public_texts(partition))]
        for partition in ("train", "test")
    }
    for examples in official.values():
        if Counter(example.label for example in examples) != {0: 12500, 1: 12500}:
            raise ValueError("IMDB official split에는 클래스마다 12,500개 리뷰가 필요합니다.")

    rng = Random(seed)
    train, validation = [], []
    for label in (0, 1):
        group = [example for example in official["train"] if example.label == label]
        rng.shuffle(group)
        validation.extend(group[:2500])
        train.extend(group[2500:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return {"train": train, "validation": validation, "test": official["test"]}


def require_content(mask: Tensor) -> None:
    if mask.ndim != 2 or mask.shape[0] == 0 or not mask.any(dim=1).all():
        raise ValueError("각 입력에는 선택 가능한 본문 토큰이 하나 이상 필요합니다.")
