"""Скалярный фильтр Калмана смещения AHRS: (17), п. 5.3, с исправлением из п. 6.1 TASK.md."""
from __future__ import annotations


class BiasFilter:
    """(17), п. 5.3. Смещение b = φ_AHRS − φ_ист, модель — случайное блуждание. Все величины в радианах.

    q — скорость роста дисперсии (рад²/с), а не дисперсия на такт, поэтому фильтр работает
    при любой частоте кадров.

    Измерение — само смещение z = φ_AHRS − φ_изм, где φ_изм — угол, измеренный по изображению.
    Через поправку (16): φ_изм = φ_исп + Δ, поэтому при φ_исп = φ_AHRS − b̂ выходит z = b̂ − Δ.
    В документе измерением названа сама Δ — это ошибка: Δ = −b, и смещение бы удвоилось.
    """

    def __init__(self, q: float, r: float, p0: float, b0: float = 0.0):
        self.q, self.r = q, r
        self.b, self.P, self.p0 = b0, p0, p0

    @property
    def sigma(self) -> float:
        """√P — неопределённость b̂, рад."""
        return self.P ** 0.5

    def restart(self) -> None:
        """P = P₀: прежняя оценка смещения неверна, следующее измерение её почти заменит."""
        self.P = self.p0

    def predict(self, dt: float) -> None:
        """(17). P⁻ = P + q·Δt; b̂ не меняется. dt — время с прошлого прогноза, с."""
        if dt < 0:
            raise ValueError("время кадров должно возрастать")
        self.P += self.q * dt

    def correct(self, z: float) -> float:
        """(17). K = P⁻/(P⁻ + r), b̂ += K·(z − b̂), P = (1 − K)·P⁻. Возвращает K."""
        gain = self.P / (self.P + self.r)
        self.b += gain * (z - self.b)
        self.P *= 1.0 - gain
        return gain
