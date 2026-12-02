# PROVENANCE: 04_calculations/code/20261201_restructure/figures/fig_prl_fig1_story.py (copied 2026-12-01 for package version 1.3.0, recopied 2026-12-02 after the final axis labels; path substitutions in PACKAGE_PATCHES.json)
"""PRL v13 Fig. 1 (two columns, three panels): the zero-point barrier, the race, and the top-quark ladder.

(a) Radial potential U(r) of the Higgs zero mode (units 1/L) for lambda = -0.012 at box-A couplings (mu = 1/L =
    3.37e15 GeV), 2D model with the transported DMC correction (2D_Gdmcs, main model of C170 S2):
    kappa = 0 (gauge zero-mode couplings off: monotonic runaway) and kappa = 1 (well, barrier, resonance level eps,
    tunneling arrow).  Data: data/C170_potential_kappa_lam-0.012.csv (columns U_with_k0.00, U_with_k1.00);
    level eps from data/C170_S2_summary.json, S2_2D_Gdmcs_k1.0000.at."-0.012".eps.
(b) Half-life N* = ln2/Gamma(lambda_SM(mu; m_t)) of the five static boxes (box couplings of 172.6) for
    m_t = 172.2/172.6/173.0 GeV (data/E4_Nstar_boxes.csv, Nstar_C170), and the effective remaining duration
    N_eff,rem = I(tau0)/gamma(tau0) of the expanding branch started at mu0 = mu_b/sqrt(cosh 2 tau0), m_t = 172.6
    (data/E4_race_panel.csv, series 'branch'); turning point (tau0 = 0) filled; starts at L0/L_b = 1.06, 1.24, 1.94
    (tau0 = 0.25, 0.5, 1; data/E4_later_start.csv) open.
(c) Top-quark ladder; all numbers as stated in the Letter (main.tex, v13): lambda(mu_b) = 0 at 171.09 GeV; P1 = 0.9,
    0.5, 0.1 at 172.50, 172.96, 173.42 GeV; measured 172.60 +- 0.27 GeV; FCC-ee 95% thresholds 172.7 and 173.7 GeV;
    metastability bound in infinite space 177.7 GeV.

Output: ROOT/06_paper_draft/versions/v13/PRL/figures/prl_fig1_story.pdf (vector, deterministic metadata) and the
300-dpi preview ROOT/00_HANDOFF/20261201_Claude_Restructure/drafts/prl_fig1_story.png.
usage: python -B fig_prl_fig1_story.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style_v12 as S  # noqa: E402  (local copy of the release style module)

ROOT = HERE.parents[3]
PDF_DIR = S.OUT  # package: figures/out
PNG_DIR = S.OUT  # package: figures/out
NAME = "prl_fig1_story"
DATA = HERE / "data" / "higgs" / "prl_fig1_story"  # package: data of this figure
FS = 7.5          # in-plot labels
MT_STYLE = {      # m_t -> colour, line style, line width, marker
    "172.2": (S.RAMP[1], (0, (4, 1.6)), 1.0, "v"),
    "172.6": (S.RAMP[2], "-", 1.5, "o"),
    "173.0": (S.RAMP[3], (0, (5, 1.4, 1, 1.4)), 1.0, "s"),
}
BRANCH = S.ORANGE


def rows(name, skip_comment=True):
    with open(DATA / name, newline="", encoding="utf-8") as fh:
        lines = [ln for ln in fh if not (skip_comment and ln.startswith("#"))]
    return list(csv.DictReader(lines))


# ------------------------------------------------------------------------------------------------ (a) mechanism
def _crossings(r, U, e):
    s = np.sign(U - e)
    idx = np.where(np.diff(s) != 0)[0]
    return [r[i] + (e - U[i]) * (r[i + 1] - r[i]) / (U[i + 1] - U[i]) for i in idx]


def panel_mechanism(ax):
    d = rows("C170_potential_kappa_lam-0.012.csv")
    r = np.array([float(x["r"]) for x in d])
    u0 = np.array([float(x["U_with_k0.00"]) for x in d])
    u1 = np.array([float(x["U_with_k1.00"]) for x in d])
    summ = json.loads((DATA / "C170_S2_summary.json").read_text(encoding="utf-8"))
    pt = summ["S2_2D_Gdmcs_k1.0000"]["at"]["-0.012"]
    eps, gam = pt["eps"], pt["Gamma"]
    assert pt["status"] == "ok"
    assert np.all(np.diff(u0[r > 0.3]) < 0), "kappa = 0 potential must fall monotonically"
    i_top = np.argmax(np.where(r > 2.5, u1, -np.inf))
    assert abs(u1[i_top] - pt["U_top"]) < 0.02, (u1[i_top], pt["U_top"])
    x = _crossings(r, u1, eps)
    r1, r2 = x[0], x[1]

    ax.plot(r, u0, color=S.INK2, lw=1.1, ls=(0, (3.5, 1.8)), zorder=3)
    ax.plot(r, u1, color=S.INK, lw=1.5, zorder=3)
    # resonance level: solid in the well, dotted under the barrier, arrow for the escape
    ax.plot([r1, r2], [eps, eps], color=S.AQUA, lw=1.4, zorder=4, solid_capstyle="butt")
    ax.plot([r2, x[2] if len(x) > 2 else r2 + 1.3], [eps, eps], color=S.AQUA, lw=1.0, ls=(0, (1.2, 1.2)), zorder=4)
    r3 = x[2]
    ax.annotate("", xy=(r3 + 1.05, eps), xytext=(r3 + 0.12, eps),
                arrowprops=dict(arrowstyle="-|>", color=S.AQUA, lw=1.0, mutation_scale=7), zorder=5)
    ax.text(1.45, eps + 0.12, r"$\varepsilon$", color=S.AQUA, fontsize=8.5, ha="center", va="bottom")
    ax.text(r3 + 0.55, eps + 0.22, r"$\Gamma$", color=S.AQUA, fontsize=8.5, ha="center", va="bottom")
    # curve labels in words
    ax.text(4.05, 5.15, "with gauge\nzero-point energy", color=S.INK, fontsize=FS, ha="center", va="bottom",
            linespacing=1.0)
    ax.text(0.35, -2.2, "Higgs zero\nmode alone", color=S.INK2, fontsize=FS, ha="left", va="center",
            linespacing=1.0)
    ax.set_xlim(0, 8.4)
    ax.set_ylim(-3.2, 6.6)
    ax.set_xlabel(r"$r$")
    ax.set_ylabel(r"$U(r)$", labelpad=1)
    ax.set_xticks([0, 2, 4, 6, 8])
    return dict(eps=eps, Gamma=gam, r1=r1, r2=r2, r3=r3, U_top=float(u1[i_top]))


# ------------------------------------------------------------------------------------------------ (b) the race
def panel_race(ax):
    boxes = rows("E4_Nstar_boxes.csv")
    out = {}
    for mt, (c, ls, lw, mk) in MT_STYLE.items():
        b = sorted([x for x in boxes if abs(float(x["m_t"]) - float(mt)) < 1e-9], key=lambda x: float(x["mu_GeV"]))
        mu = np.array([float(x["mu_GeV"]) for x in b])
        ns = np.array([float(x["Nstar_C170"]) for x in b])
        ax.plot(mu, ns, color=c, ls=ls, lw=lw, zorder=3)
        ax.plot(mu, ns, ls="none", marker=mk, ms=3.6, mfc=c, mec="white", mew=0.5, zorder=4)
        out[mt] = dict(zip([x["box"] for x in b], ns.round(1).tolist()))
    br = [x for x in rows("E4_race_panel.csv") if x["series"] == "branch" and abs(float(x["m_t"]) - 172.6) < 1e-9]
    br.sort(key=lambda x: float(x["tau0"]))
    mu0 = np.array([float(x["mu_GeV"]) for x in br])
    ne = np.array([float(x["Neff_remaining"]) for x in br])
    ax.plot(mu0, ne, color=BRANCH, lw=1.6, zorder=5, solid_capstyle="round")
    ls_ = [x for x in rows("E4_later_start.csv") if abs(float(x["m_t"]) - 172.6) < 1e-9
           and float(x["tau0"]) in (0.25, 0.5, 1.0)]
    for x in ls_:
        ax.plot([float(x["mu0_GeV"])], [float(x["Neff_rem=I/gamma_tau0"])], "o", ms=3.4, mfc="white", mec=BRANCH,
                mew=0.9, zorder=6)
    ax.plot([mu0[0]], [ne[0]], "o", ms=5.0, mfc=BRANCH, mec=S.INK, mew=0.6, zorder=7)
    ax.annotate("turning point", xy=(mu0[0], ne[0]), xytext=(6.5e15, 48), fontsize=FS, color=S.INK,
                ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=S.INK2, lw=0.5, shrinkA=1, shrinkB=3), zorder=8)
    ax.text(7.0e14, 5.5, "small phase of a\ntorus universe", color=BRANCH, fontsize=FS, ha="left", va="center",
            linespacing=1.0)
    # curve labels (m_t)
    for mt in MT_STYLE:
        ax.text(4.6e16, out[mt]["D"], mt, color=MT_STYLE[mt][0], fontsize=FS, ha="left", va="center")
    ax.text(2.9e17, 3.0e4, r"$m_t$ (GeV)", color=S.INK, fontsize=FS, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(2.2e12, 3.6e17)
    ax.set_ylim(1.0, 4e8)
    ax.set_xticks([1e13, 1e14, 1e15, 1e16])
    ax.set_yticks([1e0, 1e2, 1e4, 1e6, 1e8])
    ax.yaxis.set_minor_locator(plt.matplotlib.ticker.LogLocator(base=10, subs=[1.0], numticks=20))
    ax.yaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"$\mu=1/L$ (GeV)")
    ax.set_ylabel("light-crossing times", labelpad=1)
    out["turning_point"] = dict(mu=mu0[0], Neff=ne[0])
    out["later"] = [(float(x["tau0"]), float(x["L0_over_Lb"]), float(x["Neff_rem=I/gamma_tau0"])) for x in ls_]
    return out


# ------------------------------------------------------------------------------------------------ (c) the ladder
# numbers as printed in the Letter (v13 main.tex)
M0 = 171.09                                     # lambda(mu_b) = 0
MC = {"0.9": 172.50, "0.5": 172.96, "0.1": 173.42}
MT_DIRECT, MT_ERR = 172.60, 0.27
FCC_SURV, FCC_EXCL = 172.7, 173.7               # \mSurvFCC, \mExclFCC
M_META = 177.7                                  # metastability bound, infinite space
XL = (170.55, 174.45)
XR = (177.25, 178.15)


def panel_ladder(axl, axr):
    rows_y = {"nobar": 4.0, "surv": 3.0, "meas": 2.0, "fcc": 1.0, "meta": 0.0}
    hb = 0.16                                   # half height of bars
    lab_dy = 0.30                               # row label above the bar
    for a in (axl, axr):
        a.set_ylim(-0.55, 4.72)
        a.set_yticks([])
    # without the barrier: lambda(mu_b) >= 0, m_t < 171.09
    y = rows_y["nobar"]
    axl.add_patch(Rectangle((XL[0], y - hb), M0 - XL[0], 2 * hb, fc=S.GREY_FILL, ec=S.INK2, lw=0.6, zorder=2))
    axl.text(XL[0] + 0.1, y + lab_dy, r"non-negative quartic: $\lambda(\mu_b)\geq0$", fontsize=FS,
             color=S.INK, ha="left", va="bottom")
    axl.text(M0 + 0.07, y, "171.1", fontsize=FS, color=S.INK2, ha="left", va="center")
    # with the barrier: survival band
    y = rows_y["surv"]
    axl.add_patch(Rectangle((XL[0], y - hb), MC["0.9"] - XL[0], 2 * hb, fc=S.AQUA_FILL, ec="none", zorder=2))
    xs = np.linspace(MC["0.9"], MC["0.1"], 60)
    for xa, xb in zip(xs[:-1], xs[1:]):           # fading band from P1 = 0.9 to 0.1
        f = (0.5 * (xa + xb) - MC["0.9"]) / (MC["0.1"] - MC["0.9"])
        axl.add_patch(Rectangle((xa, y - hb), xb - xa, 2 * hb, fc=S.AQUA_FILL, ec="none", alpha=1 - 0.85 * f,
                                zorder=2))
    axl.plot([XL[0], MC["0.1"], MC["0.1"], XL[0]], [y + hb, y + hb, y - hb, y - hb], color=S.AQUA, lw=0.6, zorder=3)
    for p, m in MC.items():
        c = {"0.9": S.RAMP[1], "0.5": S.RAMP[2], "0.1": S.RAMP[3]}[p]
        axl.plot([m, m], [y - hb - 0.06, y + hb + 0.06], color=c, lw=1.4 if p == "0.5" else 1.0, zorder=4,
                 solid_capstyle="butt")
        axl.text(m, y - hb - 0.1, p, fontsize=FS, color=c, ha="center", va="top")
    axl.text(MC["0.9"] - 0.16, y - hb - 0.1, r"$P_1=$", fontsize=FS, color=S.INK, ha="right", va="top")
    axl.text(XL[0] + 0.1, y + lab_dy, "with zero-point barrier", fontsize=FS, color=S.INK, ha="left", va="bottom")
    # measured
    y = rows_y["meas"]
    axl.errorbar([MT_DIRECT], [y], xerr=[MT_ERR], fmt="o", ms=3.4, color=S.INK, elinewidth=1.1, capsize=2.0,
                 capthick=0.8, zorder=5)
    axl.text(MT_DIRECT - MT_ERR - 0.1, y, "measured", fontsize=FS, color=S.INK, ha="right", va="center")
    # FCC-ee 95% thresholds
    y = rows_y["fcc"]
    axl.plot([FCC_SURV, FCC_EXCL], [y, y], color=S.MUTED, lw=0.6, ls=(0, (1, 1.2)), zorder=2)
    for m, tip in ((FCC_SURV, FCC_SURV - 0.42), (FCC_EXCL, FCC_EXCL + 0.42)):
        axl.plot([m, m], [y - hb, y + hb], color=S.INK2, lw=1.0, zorder=4, solid_capstyle="butt")
        axl.annotate("", xy=(tip, y), xytext=(m, y),
                     arrowprops=dict(arrowstyle="-|>", color=S.INK2, lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0),
                     zorder=4)
    axl.text(FCC_SURV - 0.5, y, "FCC-ee", fontsize=FS, color=S.INK2, ha="right", va="center")
    axl.text(FCC_SURV - 0.05, y + hb + 0.06, r"$P_1>1/2$", fontsize=FS, color=S.INK2, ha="right", va="bottom")
    axl.text(FCC_EXCL + 0.22, y + hb + 0.06, r"$P_1<0.1$", fontsize=FS, color=S.INK2, ha="center", va="bottom")
    # infinite space: metastable for m_t < 177.7 (bar across the break)
    y = rows_y["meta"]
    for a, (x0, x1) in ((axl, XL), (axr, (XR[0], M_META))):
        a.add_patch(Rectangle((x0, y - hb), x1 - x0, 2 * hb, fc=S.GREY_FILL2, ec="none", zorder=2))
        a.plot([x0, x1], [y + hb, y + hb], color=S.MUTED, lw=0.6, zorder=3)
        a.plot([x0, x1], [y - hb, y - hb], color=S.MUTED, lw=0.6, zorder=3)
    axl.plot([XL[0], XL[0]], [y - hb, y + hb], color=S.MUTED, lw=0.6, zorder=3)
    axr.plot([M_META, M_META], [y - hb, y + hb], color=S.INK2, lw=1.0, zorder=3)
    axl.text(XL[0] + 0.1, y + lab_dy, "metastable vacuum in infinite space", fontsize=FS, color=S.INK, ha="left",
             va="bottom")
    axr.text(M_META, y + lab_dy, "177.7", fontsize=FS, color=S.INK2, ha="center", va="bottom")
    # axes and break
    axl.set_xlim(*XL)
    axr.set_xlim(*XR)
    axl.set_xticks([171, 172, 173, 174])
    axr.set_xticks([178])
    axl.xaxis.set_minor_locator(plt.matplotlib.ticker.MultipleLocator(0.5))
    axr.xaxis.set_minor_locator(plt.matplotlib.ticker.MultipleLocator(0.5))
    axl.spines["right"].set_visible(False)
    axr.spines["left"].set_visible(False)
    axl.tick_params(axis="y", which="both", left=False, right=False)
    axr.tick_params(axis="y", which="both", left=False, right=False)
    axl.tick_params(axis="x", which="both", top=True)
    d = 2.2                                     # break marks (points)
    kw = dict(marker=[(-1, -d), (1, d)], markersize=6, linestyle="none", color=S.INK2, mec=S.INK2, mew=0.6,
              clip_on=False)
    axl.plot([1, 1], [0, 1], transform=axl.transAxes, **kw)
    axr.plot([0, 0], [0, 1], transform=axr.transAxes, **kw)
    return dict(m0=M0, mc=MC)


# ------------------------------------------------------------------------------------------------ assembly
def save(fig, width=S.DOUBLE - 0.04):
    small = S.check_fontsizes(fig)
    if small:
        raise ValueError(f"text below {S.FS_MIN} pt: {small}")
    for _ in range(10):
        fig.canvas.draw()
        bb = fig.get_tightbbox(fig.canvas.get_renderer())
        w, h = fig.get_size_inches()
        if abs(bb.width - width) < 0.003:
            break
        fig.set_size_inches(w + (width - bb.width), h)
    fig.canvas.draw()
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    meta = {"CreationDate": None, "Creator": None, "Producer": None}
    fig.savefig(PDF_DIR / f"{NAME}.pdf", bbox_inches="tight", pad_inches=0.02, metadata=meta)
    fig.savefig(PNG_DIR / f"{NAME}.png", bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    return bb.width + 0.04, bb.height + 0.04


def make():
    S.use()
    fig = plt.figure(figsize=(7.0, 2.42))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.18, 1.26], wspace=0.30, left=0.06, right=0.995, bottom=0.17,
                          top=0.98)
    a = fig.add_subplot(gs[0])
    b = fig.add_subplot(gs[1])
    sub = gs[2].subgridspec(1, 2, width_ratios=[XL[1] - XL[0], XR[1] - XR[0]], wspace=0.06)
    cl = fig.add_subplot(sub[0])
    cr = fig.add_subplot(sub[1])
    ia = panel_mechanism(a)
    ib = panel_race(b)
    ic = panel_ladder(cl, cr)
    S.panel_label(a, "(a)", x=0.88, y=0.96)
    S.panel_label(b, "(b)", x=0.88, y=0.96)
    # panel (c) has no y axis labels: close the gap to (b) and widen the two segments in proportion
    pl, pr = cl.get_position(), cr.get_position()
    shift = 0.05
    k = (pr.x1 - pl.x0 + shift) / (pr.x1 - pl.x0)
    x0 = pl.x0 - shift
    cl.set_position([x0, pl.y0, pl.width * k, pl.height])
    cr.set_position([x0 + (pr.x0 - pl.x0) * k, pr.y0, pr.width * k, pr.height])
    pl, pr = cl.get_position(), cr.get_position()
    cl.set_xlabel(r"$m_t$ (GeV)")
    cl.xaxis.label.set_x((0.5 * (pl.x0 + pr.x1) - pl.x0) / pl.width)
    S.panel_label(cr, "(c)", x=0.10, y=0.96)
    size = save(fig)
    print(NAME, f"size {size[0]:.3f} x {size[1]:.3f} in", ia, ib, ic)


if __name__ == "__main__":
    make()
