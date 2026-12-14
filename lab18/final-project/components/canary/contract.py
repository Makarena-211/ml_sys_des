"""Shared configuration only; student algorithms live in src/rollout.py."""
from dataclasses import dataclass, field


SCORE_BINS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.1, 1.0)
REVIEW_THRESHOLD = 0.1


@dataclass(frozen=True)
class Rules:
    min_samples: int = 400
    min_successes: int = 400
    min_error_delta: float = 0.005
    alpha: float = 0.05
    max_looks: int = 16
    max_p99_ms: float = 100.0
    max_review_rate: float = 0.015
    max_psi: float = 0.1

    def __post_init__(self):
        if (self.min_samples < 1 or self.min_successes < 1
                or self.max_looks < 1 or not 0 < self.alpha < 1
                or not 0 <= self.min_error_delta <= 1
                or not self.max_p99_ms > 0
                or not 0 <= self.max_review_rate <= 1
                or not self.max_psi > 0):
            raise ValueError("invalid rules")


@dataclass(frozen=True)
class Plan:
    shares: tuple = (0.01, 0.05, 0.25, 1.0)
    hold_windows: int = 2
    max_windows_per_step: int = 4
    rules: Rules = field(default_factory=Rules)

    def __post_init__(self):
        if (not self.shares or self.shares[-1] != 1.0
                or any(not 0 < x <= 1 for x in self.shares)
                or any(a >= b for a, b in zip(self.shares, self.shares[1:]))
                or not 1 <= self.hold_windows <= self.max_windows_per_step
                or len(self.shares) * self.max_windows_per_step > self.rules.max_looks):
            raise ValueError("invalid plan or insufficient look budget")
