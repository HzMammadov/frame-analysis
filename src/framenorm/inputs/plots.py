"""Графики последовательности: углы, смещение AHRS, статус во времени и ошибки против истины."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .estimator import AHRS_ONLY, ECC, FAILED, HORIZON
from .report import pair_column
from .viz import plt, save_figure

# крен и дифферент сохраняют свой цвет на всех графиках
C_PHI, C_THETA = "#257de0", "#f47230"
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS_ROWS = ((HORIZON, "горизонт", "#0aac23"), (ECC, "ECC", "#fbb315"),
               (AHRS_ONLY, "только AHRS", "#f18a59"), (FAILED, "нет угла", "#dc3c3d"))


def _style(ax, title: str, ylabel: str = "") -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(AXIS)


def _legend(ax) -> None:
    ax.legend(loc="lower left", bbox_to_anchor=(1.005, 0.0), frameon=False, fontsize=9, labelcolor=INK)


def _status_panel(ax, t: np.ndarray, rows: list[dict]) -> None:
    status = np.array([r["status"] for r in rows])
    for y, (key, _, color) in enumerate(STATUS_ROWS):
        ax.plot(t[status == key], np.full((status == key).sum(), y), "s", ms=5, color=color)
    _style(ax, "Статус кадра")
    ax.set_yticks(range(len(STATUS_ROWS)), [name for _, name, _ in STATUS_ROWS])
    ax.set_ylim(len(STATUS_ROWS) - 0.5, -0.5)


def _save(out: Path, name: str, fig) -> list[Path]:
    """PNG для просмотра и PDF (векторный) для текста диссертации."""
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for p in paths:
        save_figure(p, fig)
    plt.close(fig)
    return paths


def plot_sequence(out, rows: list[dict], true_bias: np.ndarray | None = None) -> list[Path]:
    """Углы, по которым построены кадры; b̂ (в режиме с AHRS); статус. true_bias — N×2, градусы."""
    t = np.array([r["t"] for r in rows])
    angles, bias = pair_column(rows, "{}_deg"), pair_column(rows, "b_{}_deg")
    with_bias = not np.isnan(bias).all()
    ratios = [3, 3, 1.5] if with_bias else [3, 1.5]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(11, 2.3 * sum(ratios) / 2.2), sharex=True, dpi=150,
                             gridspec_kw={"height_ratios": ratios}, layout="constrained")

    ax = axes[0]
    ax.plot(t, angles[:, 0], lw=2, color=C_PHI, label="крен φ")
    ax.plot(t, angles[:, 1], lw=2, color=C_THETA, label="дифферент θ")
    _style(ax, "Углы, по которым построены кадры", "градусы")
    _legend(ax)

    if with_bias:
        ax = axes[1]
        if true_bias is not None:
            for i in (0, 1):
                ax.plot(t, true_bias[:, i], lw=1.5, ls=(0, (6, 4)), color=INK_2,
                        label="истинное смещение" if i == 0 else None)
        ax.plot(t, bias[:, 0], lw=2, color=C_PHI, label=r"$\hat{b}_\varphi$")
        ax.plot(t, bias[:, 1], lw=2, color=C_THETA, label=r"$\hat{b}_\theta$")
        _style(ax, "Оценка смещения AHRS", "градусы")
        _legend(ax)

    _status_panel(axes[-1], t, rows)
    axes[-1].set_xlabel("время, с", color=INK_2)
    return _save(Path(out), "plots", fig)


def plot_errors(out, rows: list[dict], truth: np.ndarray) -> list[Path]:
    """Ошибка углов против истинных: до коррекции (сырой AHRS) и после."""
    t = np.array([r["t"] for r in rows])
    error = pair_column(rows, "{}_deg") - truth
    raw = pair_column(rows, "{}_ahrs_deg") - truth
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.8), sharex=True, dpi=150,
                             gridspec_kw={"height_ratios": [3, 3, 1.5]}, layout="constrained")
    for i, (name, color) in enumerate((("крена φ", C_PHI), ("дифферента θ", C_THETA))):
        ax = axes[i]
        if not np.isnan(raw).all():
            ax.plot(t, raw[:, i], lw=1.5, color="#9c9c9c", label="AHRS без коррекции")
        ax.plot(t, error[:, i], lw=2, color=color, label="угол кадра")
        _style(ax, f"Ошибка {name}", "градусы")
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        _legend(ax)
    _status_panel(axes[2], t, rows)
    axes[2].set_xlabel("время, с", color=INK_2)
    return _save(Path(out), "errors", fig)
