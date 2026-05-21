"""Iterator that alternates large/small patch loaders like the legacy trainer."""

from __future__ import annotations

import random
from typing import Iterator

from torch.utils.data import DataLoader


class MultiResolutionTrainLoader:
    def __init__(
        self,
        large_loader: DataLoader,
        small_loader: DataLoader | None,
        small_prob: float,
    ):
        self.large_loader = large_loader
        self.small_loader = small_loader
        self.small_prob = small_prob

    def __len__(self) -> int:
        return len(self.large_loader)

    def __iter__(self) -> Iterator:
        large_iter = iter(self.large_loader)
        small_iter = iter(self.small_loader) if self.small_loader else None
        for _ in range(len(self.large_loader)):
            use_small = small_iter is not None and random.random() < self.small_prob
            try:
                if use_small:
                    yield next(small_iter)
                else:
                    yield next(large_iter)
            except StopIteration:
                if use_small:
                    small_iter = iter(self.small_loader)
                    yield next(large_iter)
                else:
                    break
