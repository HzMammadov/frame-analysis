"""Общее для экспериментов: рендер кадров в общий файл, СКО, оформление графиков."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from framenorm.inputs.plots import AXIS, INK, INK_2, _style
from framenorm.inputs.viz import plt, save_figure
from framenorm.synth.sequence import SequenceSpec, render_frame

# Синий и оранжевый на других графиках проекта — крен и дифферент, поэтому здесь их нет
GRAY, AQUA, VIOLET, MAGENTA = INK_2, "#00b894", "#6a4ce2", "#d6457e"


def init_worker() -> None:
    cv2.setNumThreads(1)                 # параллельно работают процессы, а не потоки OpenCV


def _render(task) -> None:
    spec, path, indices, first = task
    frames = np.load(path, mmap_mode="r+")
    for i in indices:
        frames[i - first] = render_frame(spec, i).image
    frames.flush()


def render_all(pool, specs: list[SequenceSpec], folder: str, first: list[int] | None = None) -> list[str]:
    """Рендерит записи в файлы .npy, по одному на запись. first — номер первого нужного кадра записи."""
    first = first or [0] * len(specs)
    paths, tasks = [], []
    for k, (sp, i0) in enumerate(zip(specs, first)):
        paths.append(str(Path(folder) / f"{k}.npy"))
        np.lib.format.open_memmap(paths[-1], "w+", np.uint8, (sp.n_frames - i0, sp.height, sp.width, 3)).flush()
        tasks += [(sp, paths[-1], range(i0 + j, sp.n_frames, 4), i0) for j in range(4)]
    list(pool.map(_render, tasks))
    return paths


def rms(e: np.ndarray, axis=0) -> np.ndarray:
    return np.sqrt((e ** 2).mean(axis=axis))


def num(v: float, digits: int = 2) -> str:
    return "нет" if np.isnan(v) else f"{v:.{digits}f}".replace(".", ",")


def two_panels():
    return plt.subplots(1, 2, figsize=(11, 4.8), dpi=150, sharey=True, layout="constrained")


def style_panel(ax, title: str, xlabel: str, first: bool) -> None:
    _style(ax, title, "градусы" if first else "")
    ax.set_xlabel(xlabel, color=INK_2)
    for ticks in (ax.xaxis, ax.yaxis):
        ticks.set_major_formatter(lambda v, _: f"{v:.10g}".replace(".", ","))


def finish(fig, axes, base: Path) -> None:
    """Общая легенда под графиками, PNG для просмотра и PDF для текста диссертации."""
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False, fontsize=9, labelcolor=INK)
    for ext in ("pdf", "png"):
        save_figure(base.with_suffix(f".{ext}"), fig)
    plt.close(fig)


__all__ = ["AQUA", "AXIS", "GRAY", "INK", "INK_2", "MAGENTA", "VIOLET", "finish", "init_worker", "num", "render_all",
           "rms", "style_panel", "two_panels"]
