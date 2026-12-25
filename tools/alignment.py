"""Сопоставление углов по горизонту с углами AHRS: сдвиг времени, передаточная функция, установка камеры.

Нужно до прогона на реальных данных (пп. 3.2 и 4 docs/TEST_PLAN.md): отличить сдвиг времени, фильтр прибора,
разворот осей и ошибку в порядке столбцов. Углы — в градусах, время — в секундах.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from framenorm.core.geometry import M_BC, mount_rotation, r_trunc


def angles_from_line(v_center, gamma_deg, K, R_bc=None) -> np.ndarray:
    """Крен и дифферент судна по прямой горизонта исходного кадра, точно: N×2, градусы.

    Прямая и центр камеры задают горизонтальную плоскость. Её нормаль в осях камеры — Kᵀ·l, в осях судна —
    «вниз» Rᵀ·e_z = (−sin θ, sin φ·cos θ, cos φ·cos θ).
    """
    v, g = np.atleast_1d(np.asarray(v_center, float)), np.tan(np.radians(np.atleast_1d(np.asarray(gamma_deg, float))))
    line = np.stack([-g, np.ones_like(g), g * K[0, 2] - v], axis=1)         # v − v_c − g·(u − c_x) = 0, вниз — плюс
    n = line @ K @ (M_BC.T if R_bc is None else R_bc).T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return np.degrees(np.stack([np.arctan2(n[:, 1], n[:, 2]), -np.arcsin(n[:, 0])], axis=1))


def _centered(x):
    return x - x.mean(axis=0)


@dataclass
class Shift:
    tau_s: float            # время камеры = время AHRS + τ
    r: float                # корреляция при этом сдвиге
    r0: float               # без сдвига
    parts: list[float]      # τ по третям записи: разброс показывает точность


def at(t, ta, xa) -> np.ndarray:
    """Показания прибора в моменты t, линейно. xa — N или N×2 (крен, дифферент)."""
    xa = np.asarray(xa, float)
    return np.interp(t, ta, xa) if xa.ndim == 1 else np.stack([np.interp(t, ta, c) for c in xa.T], axis=1)


def correlation_curve(t, x, ta, xa, taus) -> np.ndarray:
    """Корреляция x(t) и xa(t − τ). Для N×2 — общая по обеим осям."""
    x = _centered(x)
    out = []
    for tau in taus:
        y = _centered(at(t - tau, ta, xa))
        out.append(float((x * y).sum() / max(np.sqrt((x ** 2).sum() * (y ** 2).sum()), 1e-12)))
    return np.array(out)


WAVE_BAND_HZ = (0.35, 1.3)          # качка малого катера; медленнее — ошибка прибора на поворотах и при разгоне


def wave_band(x, fs: float, band: tuple[float, float] = WAVE_BAND_HZ) -> np.ndarray:
    """Составляющая в полосе частот качки, без сдвига фазы. N×2, NaN заполняются линейно, края отражаются."""
    x, k = np.array(x, float), np.arange(len(x))
    for i in range(x.shape[1]):
        ok = np.isfinite(x[:, i])
        x[:, i] = np.interp(k, k[ok], x[ok, i])
    n = len(x)
    F = np.fft.rfft(np.concatenate([x, x[::-1]]) - x.mean(axis=0), axis=0)
    f = np.fft.rfftfreq(2 * n, 1 / fs)
    F[(f < band[0]) | (f > band[1])] = 0
    return np.fft.irfft(F, 2 * n, axis=0)[:n]


def best_shift(t, x, ta, xa, limit_s: float = 0.5, step_s: float = 0.005, parts: int = 3) -> Shift:
    """Сдвиг τ, при котором корреляция x(t) и xa(t − τ) наибольшая. t — моменты кадров с горизонтом."""
    taus = np.arange(-round(limit_s / step_s), round(limit_s / step_s) + 1) * step_s

    def peak(sel):
        c = correlation_curve(t[sel], x[sel], ta, xa, taus)
        k = int(np.clip(np.argmax(c), 1, len(c) - 2))
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        off = 0.5 * (c[k - 1] - c[k + 1]) / den if abs(den) > 1e-15 else 0.0
        return float(taus[k] + np.clip(off, -1, 1) * step_s), float(c.max())

    every = np.ones(len(t), bool)
    tau, r = peak(every)
    edges = np.linspace(0, len(t), parts + 1).astype(int)
    thirds = [peak(np.arange(a, b))[0] for a, b in zip(edges, edges[1:]) if b - a > 20]
    return Shift(tau, r, float(correlation_curve(t, x, ta, xa, [0.0])[0]), thirds)


@dataclass
class Transfer:
    """Передаточная функция «прибор → горизонт»: Y(f) = G(f)·X(f), X — углы AHRS, Y — углы по горизонту."""
    f: np.ndarray           # Гц
    gain: np.ndarray        # |G|, матрица 2×2 на каждую частоту: строка — ось горизонта, столбец — ось AHRS
    phase_deg: np.ndarray   # фаза G; < 0 — горизонт отстаёт от AHRS
    coherence: np.ndarray   # множественная когерентность осей горизонта: доля мощности, объяснённая обеими осями AHRS
    power: np.ndarray       # спектральная плотность X (крен, дифферент), град²/Гц
    segments: int


def transfer_function(x, y, fs: float, nperseg: int = 64, max_missing: float = 0.2) -> Transfer | None:
    """Оценка по Уэлчу: окно Ханна, перекрытие 50 %. x, y — N×2 на равномерной сетке, NaN — горизонта нет.

    Короткие пропуски y заполняются линейно, отрезки с долей пропусков больше max_missing не берутся.
    """
    y, x = np.array(y, float), np.asarray(x, float)
    ok, k = np.isfinite(y).all(axis=1), np.arange(len(y))
    if ok.sum() < nperseg:
        return None
    for i in (0, 1):
        y[~ok, i] = np.interp(k[~ok], k[ok], y[ok, i])
    w = np.hanning(nperseg)[:, None]
    X, Y = [], []
    for a in range(0, len(y) - nperseg + 1, nperseg // 2):
        s = slice(a, a + nperseg)
        if (~ok[s]).mean() <= max_missing:
            X.append(np.fft.rfft(_centered(x[s]) * w, axis=0))
            Y.append(np.fft.rfft(_centered(y[s]) * w, axis=0))
    if len(X) < 3:
        return None
    X, Y = np.array(X), np.array(Y)                                    # отрезок × частота × ось
    Sxx = np.einsum("sfi,sfj->fij", X.conj(), X)                       # матрицы 2×2 на частоту
    Sxy = np.einsum("sfi,sfj->fij", X.conj(), Y)
    Syy = np.einsum("sfi,sfi->fi", Y.conj(), Y).real
    Sxx = Sxx + np.eye(2) * 1e-9 * np.trace(Sxx, axis1=1, axis2=2).real[:, None, None]
    G = np.linalg.solve(Sxx, Sxy)                                      # Y = X·G
    explained = np.einsum("fji,fji->fi", G.conj(), Sxy).real
    G = np.swapaxes(G, 1, 2)
    scale = 2.0 / (fs * (w ** 2).sum() * len(X))
    return Transfer(np.fft.rfftfreq(nperseg, 1 / fs)[1:], np.abs(G)[1:], np.degrees(np.angle(G))[1:],
                    (explained / np.maximum(Syy, 1e-30))[1:], (np.einsum("fii->fi", Sxx).real * scale)[1:], len(X))


def yaw_from_waves(line_wave_deg, ahrs_wave_deg) -> float:
    """Разворот камеры по курсу ψ₀, градусы, по перекрёстной связи крена и дифферента в полосе качки.

    При малых углах φ_к = g₁φ + ψ₀θ, θ_к = g₂θ − ψ₀φ. Усиления g свободны, чтобы гашение качки прибором не влияло на ψ₀.
    """
    (yf, yt), (f, t) = np.asarray(line_wave_deg, float).T, np.asarray(ahrs_wave_deg, float).T
    z = np.zeros_like(f)
    A = np.concatenate([np.stack([f, z, t], axis=1), np.stack([z, t, -f], axis=1)])
    return float(np.degrees(np.linalg.lstsq(A, np.concatenate([yf, yt]), rcond=None)[0][2]))


def fit_mount(line_angles_deg, ahrs_deg, with_yaw: bool = True, start=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """Установка камеры φ₀, θ₀, ψ₀ относительно прибора: R(φ,θ)·R_bc·Mᵀ⁻¹ видит горизонт там, где он на кадрах.

    line_angles_deg — углы самой камеры по горизонту (angles_from_line без R_bc), ahrs_deg — углы прибора
    в те же моменты. Метод Гаусса — Ньютона с весами Хьюбера. Возвращает (φ₀, θ₀, ψ₀) и остатки N×2, градусы.
    """
    y, a = np.asarray(line_angles_deg, float), np.radians(np.asarray(ahrs_deg, float))
    R = np.stack([r_trunc(*p) for p in a])

    def model(m):
        down = R[:, 2] @ (mount_rotation(*np.radians(m)) @ M_BC)         # «вниз» в осях самой камеры
        return np.degrees(np.stack([np.arctan2(down[:, 1], down[:, 2]), -np.arcsin(down[:, 0])], axis=1))

    m, free = np.array(start, float), 3 if with_yaw else 2
    for _ in range(30):
        e = y - model(m)
        s = 1.4826 * np.median(np.abs(e - np.median(e, axis=0)), axis=0) + 1e-6
        w = np.minimum(1.0, 1.5 * s / np.maximum(np.abs(e), 1e-9)) / s
        J = np.stack([(model(m + np.eye(3)[i] * 1e-3) - model(m)) / 1e-3 for i in range(free)], axis=-1)
        step = np.linalg.lstsq((J * w[..., None]).reshape(-1, free), (e * w).ravel(), rcond=None)[0]
        m[:free] += step
        if np.abs(step).max() < 1e-6:
            break
    return m, y - model(m)
