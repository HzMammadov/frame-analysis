"""Низкочастотная составляющая угла: (5), п. 2.3."""
from __future__ import annotations

import math


class LowPass:
    """(5), п. 2.3. Экспоненциальное сглаживание первого порядка: x̄ += (1 − e^(−Δt/T_ф))·(x − x̄).

    time_const — T_ф, с. При нуле сглаживания нет, x̄ равно последнему значению.
    """

    def __init__(self, time_const: float):
        self.time_const = time_const
        self.value: float | None = None          # None — значений ещё не было

    def update(self, x: float, dt: float) -> float:
        """dt — сколько времени представляет новое значение, с."""
        if self.value is None:
            self.value = x
        else:
            gain = 1.0 - math.exp(-dt / self.time_const) if self.time_const > 0 else 1.0
            self.value += gain * (x - self.value)
        return self.value
