"""Сравнительная картинка: кадр 1, кадр 2, нормализованный кадр 2 и разность."""
from __future__ import annotations

import io
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..core.horizon import to_gray  # noqa: E402
from .pair import SOURCE_IMAGE, PairResult  # noqa: E402


def save_figure(path, fig) -> None:
    """Сохраняет рисунок через память: путь может содержать нелатинские буквы."""
    buf = io.BytesIO()
    fig.savefig(buf, format=Path(path).suffix.lstrip(".") or "png")
    Path(path).write_bytes(buf.getvalue())


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def _empty(ax, w: int, h: int, text: str) -> None:
    ax.text(w / 2, h / 2, text, ha="center", va="center", fontsize=12, wrap=True)


def save_comparison(path, frame1: np.ndarray | None, frame2: np.ndarray, res: PairResult) -> None:
    h, w = frame2.shape[:2]
    cx = res.K[0, 2]
    u = np.array([0, w - 1], float)
    fig, ax = plt.subplots(2, 2, figsize=(16, 9.6), dpi=100)
    ax = ax.ravel()

    ax[0].set_title("Кадр 1 (эталон)")
    if frame1 is None:
        _empty(ax[0], w, h, "эталон не задан")
    else:
        ax[0].imshow(_rgb(frame1))
        if res.ref_horizon.valid:
            ax[0].plot(u, res.ref_horizon.v_at(u, cx), "-", color="lime", lw=1.2, label="горизонт")
        ax[0].axhline(res.v0, color="red", ls="--", lw=0.9, label=f"v₀ = {res.v0:.1f}")
        ax[0].legend(loc="lower right", fontsize=9)

    ax[1].imshow(_rgb(frame2))
    ax[1].set_title("Кадр 2 (исходный)")
    hz = res.first_horizon
    if hz is not None and hz.valid and res.angle_source == SOURCE_IMAGE:
        ax[1].plot(u, hz.v_at(u, cx), "-", color="lime", lw=1.2, label="найденный горизонт")
        ax[1].legend(loc="lower right", fontsize=9)
    ax[1].axhline(res.v0, color="red", ls="--", lw=0.9)

    if res.normalized is None:
        ax[2].set_title("Кадр 2 не нормализован (failed)")
        _empty(ax[2], w, h, res.reason)
    else:
        ax[2].imshow(_rgb(res.normalized))
        ax[2].set_title(f"Кадр 2 нормализованный ({res.status}): "
                        f"φ = {np.degrees(res.phi):.3f}°, θ = {np.degrees(res.theta):.3f}°")
        ax[2].axhline(res.v0, color="red", ls="--", lw=0.9, label="v₀")
        if res.final_horizon is not None and res.final_horizon.valid:
            ax[2].plot(u, res.final_horizon.v_at(u, cx), "-", color="lime", lw=1.2, label="горизонт после")
        ax[2].legend(loc="lower right", fontsize=9)

    if frame1 is None or res.normalized is None:
        _empty(ax[3], w, h, "разность не считается")
    else:
        diff = np.abs(to_gray(frame1).astype(np.float32) - to_gray(res.normalized).astype(np.float32))
        diff[res.mask == 0] = np.nan
        im = ax[3].imshow(diff, cmap="magma", vmin=0, vmax=40)
        m = res.metrics
        ax[3].set_title(f"|кадр 1 − нормализованный кадр 2|, ZNCC: {m['zncc_before']:.3f} → {m['zncc_after']:.3f}")
        fig.colorbar(im, ax=ax[3], fraction=0.03, pad=0.01)

    for a in ax:
        a.set_xlim(0, w)
        a.set_ylim(h, 0)
        a.axis("off")
    fig.tight_layout()
    save_figure(path, fig)
    plt.close(fig)
