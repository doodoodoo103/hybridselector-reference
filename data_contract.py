from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from random import Random

from torch import Tensor


@dataclass
class EmbeddingBatch:
    embeddings: Tensor       # [B, L, D], frozen BERT output, requires_grad=False
    attention_mask: Tensor   # [B, L], True for non-padding positions passed to BERT
    content_mask: Tensor     # [B, L], True for valid downstream content positions
    labels: Tensor           # [B], int64
    example_ids: list[str]   # Official partition and original index
    input_ids: Tensor | None = None  # [B, L], optional IDs for inspecting selected tokens


@dataclass
class SplitBatches:
    # Each sequence can be iterated again for every epoch and model.
    # Pass the same cached batches, in the same order and on the same device, to each comparison.
    train: Sequence[EmbeddingBatch]
    validation: Sequence[EmbeddingBatch]
    test: Sequence[EmbeddingBatch]

    def validate(self) -> None:
        seen: set[str] = set()
        for batches in (self.train, self.validation, self.test):
            ids = [example_id for batch in batches for example_id in batch.example_ids]
            if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
                raise ValueError("Each split must be nonempty, with globally unique example IDs.")
            seen.update(ids)


@dataclass(frozen=True)
class TextExample:
    example_id: str
    text: str
    label: int


def split_imdb(load_public_texts: Callable[[str], Sequence[tuple[str, int]]],
               seed: int = 20260721) -> dict[str, list[TextExample]]:
    """The adapter yields (review, binary label) pairs in the official partition order."""
    official = {
        partition: [TextExample(f"{partition}:{index}", text, label)
                    for index, (text, label) in enumerate(load_public_texts(partition))]
        for partition in ("train", "test")
    }
    for examples in official.values():
        if Counter(example.label for example in examples) != {0: 12500, 1: 12500}:
            raise ValueError("Each official IMDB split must contain 12,500 reviews per class.")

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
        raise ValueError("Each input must contain at least one selectable content token.")
