# PROVENANCE: 04_calculations/code/20261201_restructure/figures_single/fig_prd_v13_singles.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""Single-column figures of the PRD (v13, figure plan v3, 2026-12-01).

Each figure is one panel of an existing multi-panel figure, drawn by that figure's own script and then kept alone on a
single-column canvas (the other panels and the panel letter are removed; data, styles and labels are unchanged):
  prd_v13_landscape  <- fig_prd_casimir_shape.py, panel (b) with its colour bar: Casimir energy on a shape slice
  prd_v13_past       <- fig_prd_emptiness_gate.py, panel (b): occupation against the preparation time
  prd_v13_region     <- fig_prd_nonlinear_survival.py, panel (c): the survival region D
  prd_v13_timesym    <- fig_prd_nonlinear_survival.py, panel (b): two-branch survival against the instant of symmetry
  prd_v13_fossil     <- fig_prd_fossil_shape.py, panel (b): distribution of ln(L_max/L_min)
  prd_v13_hazard     <- fig_prd_hazard_realtime.py, panel_time(): survival of the Higgs zero mode along the turn
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_v12 as st  # noqa: E402

OUT = HERE / "out"
LETTERS = {"(a)", "(b)", "(c)", "(d)"}


def strip_letters(ax):
    for t in list(ax.texts):
        if t.get_text().strip() in LETTERS:
            t.remove()


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    small = st.check_fontsizes(fig)
    if small:
        print("SMALL TEXT", name, small)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=600 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(fig)
    print(name, "size %.3f x %.3f in" % (bb.width, bb.height))


def single(module_name, keep_attr, name, height, rect, extra=None, xlabel=None, ylabel=None):
    """Import (or reload) a module that draws a multi-panel figure at import time, keep one panel, save it."""
    plt.close("all")
    st.use()
    if module_name in sys.modules:
        mod = importlib.reload(sys.modules[module_name])
    else:
        mod = importlib.import_module(module_name)
    fig = mod.fig
    keep = [getattr(mod, keep_attr)]
    if extra:
        keep += extra(mod, fig)
    for ax in list(fig.axes):
        if ax not in keep:
            fig.delaxes(ax)
    fig.set_size_inches(st.SINGLE, height)
    keep[0].set_position(rect[0])
    for ax, r in zip(keep[1:], rect[1:]):
        ax.set_position(r)
    strip_letters(keep[0])
    if xlabel:
        keep[0].set_xlabel(xlabel)
    if ylabel:
        keep[0].set_ylabel(ylabel)
    for t in list(fig.texts):
        if t.get_text().strip() in LETTERS:
            t.remove()
    finish(fig, name)


def colorbar_axes(mod, fig):
    main = {mod.a, mod.b, mod.c}
    return [ax for ax in fig.axes if ax not in main]


def hazard():
    plt.close("all")
    st.use()
    import fig_prd_hazard_realtime as hz
    fig, ax = plt.subplots(figsize=(st.SINGLE, 2.45))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.17, top=0.97)
    hz.panel_time(ax)
    finish(fig, "prd_v13_hazard")


def make():
    single("fig_prd_casimir_shape", "b", "prd_v13_landscape", 2.55,
           [[0.15, 0.16, 0.62, 0.80], [0.80, 0.16, 0.035, 0.80]], extra=colorbar_axes)
    single("fig_prd_emptiness_gate", "b", "prd_v13_past", 2.45, [[0.15, 0.17, 0.82, 0.80]],
           xlabel=r"preparation time $T$ before the turning point ($e$-folds)",
           ylabel=r"$\sum_{n}\;|n|\,N_{n}$ per degree of freedom")
    single("fig_prd_nonlinear_survival", "c", "prd_v13_region", 2.75, [[0.15, 0.14, 0.80, 0.83]])
    single("fig_prd_nonlinear_survival", "b", "prd_v13_timesym", 2.5, [[0.14, 0.17, 0.83, 0.80]])
    single("fig_prd_fossil_shape", "b", "prd_v13_fossil", 2.4, [[0.14, 0.17, 0.83, 0.80]])
    hazard()


if __name__ == "__main__":
    matplotlib.use("Agg")
    make()
