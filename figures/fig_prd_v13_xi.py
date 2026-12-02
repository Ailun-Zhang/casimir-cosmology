# PROVENANCE: 04_calculations/code/20261201_restructure/figures_single/fig_prd_v13_xi.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
"""PRD v13 figure: the curvature coupling (single column; updated from the Letter's earlier xi figure).

(m_t, xi_H(mu_b)) plane at alpha_s(M_Z) = 0.1180:
* range allowed by vacuum stability: above the all-mode inflation bound xi_inf(m_t) at mu_b (inflation_stability_run01)
  and below xi_H ~ 1 (stability after inflation, Herranen et al. 2015; hatched above);
* zero-mode condition xi_c(m_t) (P1 within 1% of its conformal value), with the alpha_s and SM-mapping bands and the
  directly computed points (same construction as fig_prl_fig3_xi.py);
* the criterion: at m_t = 172.96 GeV (P1 = 1/2) the critical mass moves by less than 0.05 GeV for xi_H(mu_b) between
  1/6 + delta_min and 1/6 + delta_max, read from the E5 results (portal.windows["0.05"].delta).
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
import _helpers_higgs as H  # noqa: E402
import fig_prl_fig3_xi as base  # noqa: E402

E5 = HERE.parent / "higgs" / "15_scope" / "expected" / "v13" / "E5_scope" / "results.json"  # package: archived copy in higgs/15_scope
M_CRIT = 172.96
XMIN, XMAX = 171.75, 173.6
YMIN, YMAX = 0.008, 3.4


def window():
    d = json.loads(E5.read_text(encoding="utf-8"))
    lo, hi = d["portal"]["windows"]["0.05"]["delta"]
    return 1 / 6 + lo, 1 / 6 + hi


def draw(ax):
    g = H.P1Grid()
    X = H.XiUniversal()
    m = np.round(np.arange(XMIN, XMAX + 1e-9, 0.005), 3)
    P = g.at(m)
    xc = X(P)
    ok = np.isfinite(xc)
    t1 = {r["source"]: r for r in H.C("claims_run05/table1_error_budget_run05.csv")}
    s_sm = float(t1["SM TOTAL pole formulation (4-loop truncated)"]["P0.5_plus"])
    sm_lo, sm_hi = X(g.at(m - s_sm)), X(g.at(m + s_sm))
    as_lo, as_hi = X(np.interp(m, g.m, g.curve(0.1189))), X(np.interp(m, g.m, g.curve(0.1171)))
    inf = base.xi_inf_curves()["0.118"]
    mi = m[(m >= inf.mrange[0]) & (m <= inf.mrange[1])]
    # range allowed by vacuum stability during and after inflation
    ax.fill_between(mi, inf(mi), 1.0, color=S.AQUA_FILL, lw=0, zorder=0)
    ax.plot(mi, inf(mi), color=S.INK, lw=1.1, ls=(0, (4, 2)), zorder=4)
    ax.axhline(1.0, color=S.INK, lw=0.8, zorder=3)
    ax.fill_between([XMIN, XMAX], 1.0, YMAX, facecolor="none", edgecolor=S.HATCH_RED, hatch="////", lw=0, zorder=1)
    # zero-mode condition with its bands and direct points
    okb = np.isfinite(as_lo) & np.isfinite(as_hi)
    ax.fill_between(m[okb], as_lo[okb], as_hi[okb], color=S.GREY_FILL, alpha=0.75, lw=0, zorder=1)
    oks = np.isfinite(sm_lo) & np.isfinite(sm_hi)
    ax.fill_between(m[oks], sm_lo[oks], sm_hi[oks], color=S.MUTED, alpha=0.40, lw=0, zorder=2)
    ax.plot(m[ok], xc[ok], color=S.AQUA, lw=1.5, zorder=4)
    xr = H.xi_run05()
    pts = [v for k, v in xr.items() if k != "172.96"]
    ax.errorbar([v["m_t"] for v in pts], [v["xi_c"] for v in pts], yerr=[v["half_diff"] for v in pts], fmt="o",
                ms=2.8, mfc=S.SURFACE, mec=S.AQUA, ecolor=S.AQUA, mew=0.9, elinewidth=0.8, capsize=1.3, zorder=6)
    # conformal value and the resonance threshold
    ax.axhline(1 / 6, color=S.INK2, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
    ax.axhline(3 / 8, color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=3)
    lab = dict(fontsize=7.5, color=S.INK2, ha="left", va="bottom")
    ax.text(XMIN + 0.03, 1 / 6 * 1.05, r"$1/6$ (conformal)", **lab)
    ax.text(XMIN + 0.03, 3 / 8 * 1.05, r"$3/8$", **lab)
    ax.text(XMIN + 0.03, 1.08, r"$\xi_H\gtrsim1$: unstable after inflation", fontsize=7.5, color=S.INK, ha="left",
            va="bottom", bbox=dict(boxstyle="square,pad=0.1", fc=S.SURFACE, ec="none"), zorder=6)
    # the criterion and its window
    w0, w1 = window()
    ax.plot([M_CRIT, M_CRIT], [w0, w1], color=S.ORANGE, lw=2.6, solid_capstyle="butt", zorder=7)
    for y in (w0, w1):
        ax.plot([M_CRIT - 0.035, M_CRIT + 0.035], [y, y], color=S.ORANGE, lw=1.2, zorder=7)
    ax.text(M_CRIT + 0.07, 0.6, "criterion moves\n" + r"$<0.05$ GeV", color=S.ORANGE, fontsize=7.5, ha="left",
            va="center", linespacing=1.0, zorder=8)
    # curve labels
    i = int(np.argmin(np.abs(m - 172.35)))
    ax.text(m[i] + 0.02, xc[i] * 0.62, r"zero mode $\xi_c$ ($1\%$)", color=S.AQUA, fontsize=7.5, ha="left",
            va="top", fontweight="bold")
    j = int(np.argmin(np.abs(mi - 173.12)))
    ax.text(mi[j], inf(mi[j]) * 0.80, r"inflation $\xi_{\rm inf}$", color=S.INK, fontsize=7.5, ha="left", va="top")
    ax.text(172.45, 0.62, "allowed", color=S.AQUA, fontsize=8, ha="center", va="center", fontweight="bold")
    ax.set_yscale("log")
    ax.set_xlim(XMIN, XMAX)
    ax.set_ylim(YMIN, YMAX)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1.0, 3.0])
    ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "3"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"$m_t$ (GeV)")
    ax.set_ylabel(r"$\xi_H(\mu_b)$")
    levels = [0.99, 0.9, 0.5, 0.1]
    top = ax.secondary_xaxis("top")
    top.set_xticks([g.mcrit(p) for p in levels])
    top.set_xticklabels([f"{p:g}" for p in levels])
    top.tick_params(direction="in", length=3, pad=1.5)
    top.set_xlabel(r"$P_1$", labelpad=2)
    ax.tick_params(axis="x", which="both", top=False)
    return dict(window=(round(w0, 4), round(w1, 4)), m_crit_top=round(g.mcrit(0.5), 3))


def make():
    S.use()
    fig, ax = plt.subplots(figsize=(S.SINGLE, 2.75))
    fig.subplots_adjust(left=0.14, right=0.97, bottom=0.15, top=0.88)
    info = draw(ax)
    out = HERE / "out"
    small = S.check_fontsizes(fig)
    if small:
        print("SMALL TEXT", small)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"prd_v13_xi.{ext}", bbox_inches="tight", pad_inches=0.02, dpi=600 if ext == "png" else None,
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    print("prd_v13_xi", info)


if __name__ == "__main__":
    make()
