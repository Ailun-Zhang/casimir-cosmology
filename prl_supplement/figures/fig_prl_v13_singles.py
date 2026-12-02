"""Figures 1 and 2 of the Letter (single column).

Fig. 1 (prl_v13_fig1_mechanism): radial potential U(r) of the Higgs zero mode at lambda = -0.012 (box of edge 1/mu_b),
    with the couplings of the gauge zero modes scaled by kappa = 1 (SM), 0.5 and 0 at fixed one-loop energy Delta V;
    resonance level eps and width Gamma for kappa = 1. Input: data/C170_potential_kappa_lam-0.012.csv and
    data/C170_S2_summary.json.
Fig. 2 (prl_v13_fig2_race): half-life N* of the SM vacuum in a box of edge 1/mu for m_t = 172.2, 172.6 and 173.0 GeV,
    and the equivalent duration N_eff of the small phase of a torus universe that starts at the turning point (filled)
    or later (open). Drawn by panel_race() of fig_prl_fig1_story.py from data/E4_*.csv.
The input tables are copied from results/ by prepare_data_fig1.py. Output: out/prl_v13_fig1_mechanism.pdf and
out/prl_v13_fig2_race.pdf, byte-identical to the figures of the Letter.
Usage: python -I -B prepare_data_fig1.py ; python -I -B fig_prl_v13_singles.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_v12 as S  # noqa: E402
import fig_prl_fig1_story as story  # noqa: E402  (reuses rows(), panel_race(), the data folder and the styles)

OUT = HERE / "out"


def panel_mechanism_kappa(ax):
    d = story.rows("C170_potential_kappa_lam-0.012.csv")
    r = np.array([float(x["r"]) for x in d])
    u = {k: np.array([float(x[f"U_with_k{k}"]) for x in d]) for k in ("0.00", "0.50", "1.00")}
    summ = json.loads((story.DATA / "C170_S2_summary.json").read_text(encoding="utf-8"))
    pt = summ["S2_2D_Gdmcs_k1.0000"]["at"]["-0.012"]
    eps, gam = pt["eps"], pt["Gamma"]
    assert pt["status"] == "ok"
    assert np.all(np.diff(u["0.00"][r > 0.3]) < 0), "kappa = 0 must fall monotonically"
    x = story._crossings(r, u["1.00"], eps)
    r1, r2, r3 = x[0], x[1], x[2]
    ax.plot(r, u["0.00"], color=S.INK2, lw=1.1, ls=(0, (1.2, 1.4)), zorder=3)
    ax.plot(r, u["0.50"], color=S.RAMP[2], lw=1.2, ls=(0, (4, 1.6)), zorder=3)
    ax.plot(r, u["1.00"], color=S.INK, lw=1.5, zorder=3)
    ax.plot([r1, r2], [eps, eps], color=S.AQUA, lw=1.4, zorder=4, solid_capstyle="butt")
    ax.plot([r2, r3], [eps, eps], color=S.AQUA, lw=1.0, ls=(0, (1.2, 1.2)), zorder=4)
    ax.annotate("", xy=(r3 + 1.0, eps), xytext=(r3 + 0.12, eps),
                arrowprops=dict(arrowstyle="-|>", color=S.AQUA, lw=1.0, mutation_scale=7), zorder=5)
    ax.text(1.45, eps + 0.12, r"$\varepsilon$", color=S.AQUA, fontsize=8.5, ha="center", va="bottom")
    ax.text(r3 + 0.55, eps + 0.20, r"$\Gamma$", color=S.AQUA, fontsize=8.5, ha="center", va="bottom")
    i_top = int(np.argmax(np.where(r > 2.5, u["1.00"], -np.inf)))
    ax.text(r[i_top], u["1.00"][i_top] + 0.25, r"$\kappa=1$ (SM)", color=S.INK, fontsize=7.5, ha="center",
            va="bottom")
    i5 = int(np.argmax(np.where(r > 1.5, u["0.50"], -np.inf)))
    ax.text(r[i5] + 0.35, u["0.50"][i5] + 0.15, r"$\kappa=0.5$", color=S.RAMP[2], fontsize=7.5, ha="left",
            va="bottom")
    ax.text(0.45, -2.3, "$\\kappa=0$: no gauge\nzero modes", color=S.INK2, fontsize=7.5, ha="left", va="center",
            linespacing=1.0)
    ax.set_xlim(0, 8.0)
    ax.set_ylim(-3.2, 6.4)
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xlabel(r"Higgs zero mode $r$")
    ax.set_ylabel(r"$U(r)$", labelpad=1)
    return dict(eps=eps, Gamma=gam, r1=r1, r2=r2, r3=r3, U_top=float(u["1.00"][i_top]))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    small = S.check_fontsizes(fig)
    if small:
        print("SMALL TEXT", name, small)
    for ext in ("pdf",):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=600 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    plt.close(fig)
    return round(bb.width, 3), round(bb.height, 3)


def make():
    S.use()
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.35))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.17, top=0.98)
    info1 = panel_mechanism_kappa(ax)
    print("prl_v13_fig1_mechanism", save(fig, "prl_v13_fig1_mechanism"), info1)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.5))
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.17, top=0.98)
    info2 = story.panel_race(ax)
    print("prl_v13_fig2_race", save(fig, "prl_v13_fig2_race"), info2.get("turning_point"))


if __name__ == "__main__":
    make()
