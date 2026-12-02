# PROVENANCE: 04_calculations/code/20261201_restructure/figures/fig_prd_nonlinear_survival.py (copied 2026-12-01 for package version 1.3.0; path substitutions in PACKAGE_PATCHES.json)
# v13 (2026-12-01): rebuilt from 08_release/casimir-cosmology/figures/fig_prd_nonlinear_survival.py. Changes: wording
# ("instant of time symmetry", "never time-symmetric"); panel (b) adds the state-independent bound
# B = (1 + sqrt(lambda_0))/2 for the survival region enlarged by 5% with its 99% and 90% crossings; new panel (c) the
# survival region D in the plane of the outgoing aspect amplitudes with the floor circles. Two-column layout.
"""PRD figure prd_nonlinear_survival (Sec. IV, label fig:s-survival).

(a) Survival vs the amplitude factor s of the natural turning-point state (f0 = 0.30), unchanged from v12: production
    runs C142 (N = 256) and C153 run02 (N = 2048), independent implementation T19 (N = 2048), plateau history (C160),
    next order, free fields; top axis sigma_lin = s * sigma_lin(1); band s_99; tick s_50.
(b) Two-branch survival S2 of the optimal time-symmetric Gaussian vs the instant of time symmetry h|t_x| (as v12),
    plus the bound P(X in 1.05 D) <= B = (1 + sqrt(lambda_0(G/1.05^2)))/2 valid for every time-symmetric state
    (E2: B(G) table of results.json "B_table", log-linear in G as in cd_analysis.py; G(h|t_x|) from C_B_vs_tx.csv),
    with its 99% and 90% crossings (0.306, 0.411 = results.json C_thresholds "*_D_x1.05").
(c) Survival region D in the plane (beta_{d,+}, beta_{d2,+}) of the outgoing aspect amplitudes (E2 fate map, 48
    directions plus the cusp refinement, results.json A.theta_all_deg / a_crit_all; the 48 directions equal
    A_fatemap.csv), with circles of radius 1 and 3 sigma_floor (sigma_floor = 0.104, Table of the paper).
Data: ./data/shape (as v12) and ./data/E2 (copied from 04_calculations/results/20261201_restructure/E2_survival_bound).
"""
from __future__ import annotations

import csv
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

import style_v12 as st
import _helpers_shape as hs
from _out_v13 import publish

st.use()
C142 = st.load_json("shape/C142_summary.json")
C153 = st.load_json("shape/C153_summary.json")
R02 = st.load_json("shape/C153_run02_summary.json")
T19 = st.load_json("shape/D114_own.json")
C160 = st.load_json("shape/C160_summary.json")
V4 = st.load_json("shape/BLIND_RESULTS.json")
HI = st.load_csv("shape/fossil_draws_R5_hi.csv")
E2 = st.load_json("shape/E2/results.json")  # package: data/shape/E2
CB = st.load_csv("shape/E2/C_B_vs_tx.csv")
FM = st.load_csv("shape/E2/A_fatemap.csv")

fig = plt.figure(figsize=(st.DOUBLE, 2.45))
gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.13, 0.93], wspace=0.34, left=0.06, right=0.99, bottom=0.165,
                      top=0.85)
a, b, c = (fig.add_subplot(gs[k]) for k in range(3))
EB = dict(fmt="none", elinewidth=0.6, capsize=0, zorder=3)

# (a) survival vs amplitude factor s (unchanged) ---------------------------------------------------------------------
sets = C142["sets"]
s_pr = np.array([1, 2, 3, 4, 5, 7, 10, 20, 40])
pr = [sets[f"amp_s{s}"] for s in s_pr]
p_pr = np.array([r["survival"] for r in pr])
hs.check("C142 amp_threshold vs sets", float(np.sum(p_pr)), float(np.sum(C142["amp_threshold"]["survival"])), 1e-12)
lo_pr, hi_pr = np.array([r["survival_wilson95"] for r in pr]).T
a.plot(s_pr, p_pr, color=st.ORANGE, lw=1.1, zorder=2)
hs.errbar(a, s_pr, p_pr, lo_pr, hi_pr, ecolor=st.ORANGE, **EB)
a.plot(s_pr, p_pr, "o", ms=3.4, mfc=st.SURFACE, mec=st.ORANGE, mew=0.9, zorder=4)
r2 = R02["lo_amp"]["rows"]
s_r2 = np.array([r["s"] for r in r2])
p_r2 = np.array([r["p"] for r in r2])
lo_r2, hi_r2 = np.array([r["wilson95"] for r in r2]).T
hs.errbar(a, s_r2, p_r2, lo_r2, hi_r2, ecolor=st.ORANGE, **EB)
a.plot(s_r2, p_r2, "s", ms=3.4, color=st.ORANGE, mec=st.ORANGE, zorder=5)
tl = T19["turn_lead"]
s_t = np.array([1, 3, 5, 10, 20, 40])
p_t = np.array([tl[f"s={s}"]["frac"] for s in s_t])
lo_t, hi_t = np.array([tl[f"s={s}"]["wilson95"] for s in s_t]).T
hs.errbar(a, s_t, p_t, lo_t, hi_t, ecolor=st.INK, **EB)
a.plot(s_t, p_t, "D", ms=3.0, color=st.INK, mec=st.INK, zorder=5)
pl = C160["plateau"]
s_pl = np.array([1, 3, 5, 10])
for s in s_pl:
    assert pl[f"pl_amp_s{s}"]["n_flips"] == 0
a.plot(s_pl, [pl[f"pl_amp_s{s}"]["frac"] for s in s_pl], "+", ms=7, mew=1.0, color=st.INK2, zorder=6)
nx = C153["B_next_order"]["NL"]
s_nx = [1, 3, 5, 10]
nxa = {s: nx[f"nx_amp_s{s}"]["survival"] for s in s_nx}
for r in R02["nx_amp"]["rows"]:                       # N = 2048 replaces N = 256 where both exist (s = 3)
    nxa[r["s"]] = r["p"]
s_n = np.array(sorted(nxa))
a.plot(s_n, [nxa[s] for s in s_n], color=st.ORANGE, lw=0.9, ls=(0, (4, 2)), zorder=2)
fr = {1: sum(int(r["survivor"]) for r in HI) / len(HI)}
for s in (3, 5, 10):
    fr[s] = sets[f"var_r0_amp_s{s}"]["survival"]
s_f = np.array(sorted(fr))
a.plot(s_f, [fr[s] for s in s_f], color=st.MUTED, lw=0.9, ls=(0, (1, 1.3)), marker="o", ms=2.6, zorder=2)
s99_lo = R02["lo_amp"]["s99_loglinear"]["central"]
s99_hi = tl["s99_surv"]
s50 = tl["s50_surv"]
a.axvspan(s99_lo, s99_hi, color=st.AQUA_FILL, lw=0, zorder=0)
a.axhline(0.99, color=st.MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
a.axhline(0.5, color=st.MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
a.plot([s50, s50], [0.0, 0.5], color=st.MUTED, lw=0.6, zorder=1)
a.text(1.0, 0.60, rf"$s_{{99}}\simeq$" + "\n" + f"{s99_lo:.1f}–{s99_hi:.2f}", fontsize=7,
       color=st.INK2, ha="left", va="center", linespacing=1.1)
a.annotate(rf"$s_{{50}}={s50:.1f}$", (s50, 0.5), xytext=(11.0, 0.545), fontsize=7, color=st.INK2, ha="left",
           va="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=0))
a.text(45, 0.975, "99%", fontsize=7, color=st.MUTED, ha="right", va="top")
a.text(45, 0.475, "50%", fontsize=7, color=st.MUTED, ha="right", va="top")
a.annotate("free fields", (10, fr[10]), xytext=(14, 0.84), fontsize=7, color=st.INK2, ha="left", va="center",
           arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=2))
s_mid = 8.0                                            # point on the next-order curve (log-linear between 5 and 10)
y_mid = nxa[5] + (nxa[10] - nxa[5]) * np.log(s_mid / 5) / np.log(2)
a.annotate("next order", (s_mid, y_mid), xytext=(12.5, 0.67), fontsize=7, color=st.INK2, ha="left", va="center",
           arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=2))
h = [a.plot([], [], "o", ms=3.4, mfc=st.SURFACE, mec=st.ORANGE, mew=0.9, label="256 draws")[0],
     a.plot([], [], "s", ms=3.4, color=st.ORANGE, label="2048 draws")[0],
     a.plot([], [], "D", ms=3.0, color=st.INK, label="independent\nimplementation")[0],
     a.plot([], [], "+", ms=7, mew=1.0, color=st.INK2, label="plateau background")[0]]
a.legend(handles=h, loc="lower left", fontsize=7, handlelength=1.0, handletextpad=0.4, borderaxespad=0.3,
         labelspacing=0.25, frameon=True, facecolor=st.SURFACE, edgecolor="none", framealpha=1.0, borderpad=0.2)
a.set_xscale("log")
a.set_xlim(0.9, 48)
a.set_ylim(-0.02, 1.04)
hs.plain_log(a, "x")
a.set_xlabel(r"amplitude factor $s$ of the natural state")
a.set_ylabel("surviving fraction")
sig1 = sets["amp_s1"]["rms_lin_all"]["aspect"]
top = a.secondary_xaxis("top", functions=(lambda s: s * sig1, lambda x: x / sig1))
top.set_xticks([0.2, 0.5, 1, 2, 4])
top.xaxis.set_major_formatter(lambda v, p: f"{v:g}")
top.xaxis.set_minor_formatter(lambda v, p: "")
top.set_xlabel(r"outgoing linear amplitude $\sigma_{\rm lin}$", labelpad=3)
st.panel_label(a, "(a)", x=0.03, y=0.82)

# (b) two-branch survival vs instant of time symmetry -----------------------------------------------------------------
grid = C153["A1_conditional_theorem"]["grid"]
t1 = np.array([g["tau"] for g in grid])
p1 = np.array([g["two_branch"] for g in grid])
lo1, hi1 = np.array([g["two_branch_wilson95"] for g in grid]).T
hs.errbar(b, t1, p1, lo1, hi1, ecolor=st.ORANGE, **EB)
b.plot(t1, p1, "o", ms=3.4, mfc=st.SURFACE, mec=st.ORANGE, mew=0.9, zorder=4)
rr = R02["lo_t"]["rows"]
assert R02["lo_t"]["B_failures_pooled"]["fail"] == 0      # mirror branch never fails: S2 = S_A to 4e-4
t2 = np.array([r["tau"] for r in rr])
p2 = np.array([r["A"]["p"] for r in rr])
lo2, hi2 = np.array([r["A"]["wilson95"] for r in rr]).T
hs.errbar(b, t2, p2, lo2, hi2, ecolor=st.ORANGE, **EB)
b.plot(t2, p2, "s", ms=3.4, color=st.ORANGE, zorder=5)
cv = V4["item2_nonlinear_survival"]["curves_fwd"]["N2048"]
tv = -np.array(cv["tx"])
keep = tv >= 0
o = np.argsort(tv[keep])
b.plot(tv[keep][o], np.array(cv["S"])[keep][o], color=st.INK, lw=0.8, zorder=3)
t_pl = {"pl_r1_tx-0.5": 0.5, "pl_r1_tx-1.0": 1.0, "pl_r1_txF": 0.5 * np.arcsinh(np.sqrt(C153["B_next_order"]
                                                                                     ["G_tables"]["E_xi030"]["kappa"]))}
for k, x in t_pl.items():
    assert pl[k]["n_flips"] == 0
    b.plot([x], [pl[k]["frac"]], "+", ms=7, mew=1.0, color=st.INK2, zorder=6)

# state-independent bound for the region enlarged by 5%: B(G / 1.05^2), B(G) log-linear in G (cd_analysis.py)
BT = sorted(E2["B_table"], key=lambda r: r["G"])
lnG = np.log([r["G"] for r in BT])
Bv = np.array([r["B"] for r in BT])


def B_of_G(g):
    return np.interp(np.log(np.maximum(g, 1.0)), lnG, Bv)


t_cb = np.array([float(r["h_tx"]) for r in CB])
G_cb = np.array([float(r["G"]) for r in CB])
hs.check("E2 B(G) table vs C_B_vs_tx (region D)", float(np.max(np.abs(B_of_G(G_cb) - [float(r["B"]) for r in CB])))
         + 1.0, 1.0, 1e-6)
B105 = B_of_G(G_cb / 1.05 ** 2)
thr = E2["C_thresholds"]
tb99, tb90 = thr["0.99_D_x1.05"]["tx"], thr["0.9_D_x1.05"]["tx"]
for tq, lev in ((tb99, 0.99), (tb90, 0.90)):            # crossings of the drawn curve agree with the archived roots
    hs.check(f"bound crossing {lev}", float(np.interp(-lev, -B105, t_cb)), tq, 5e-3)
assert round(tb99, 2) == 0.31 and round(tb90, 2) == 0.41
XB = 1.15                                               # the bound is drawn up to the break before the infinity column
kb = t_cb <= XB
BCOL, BLS = st.INK2, (0, (5, 1.6))
b.plot(t_cb[kb], B105[kb], color=BCOL, lw=1.3, ls=BLS, zorder=2)

# thresholds: Gaussian (aqua, solid) and bound (grey, dashed)
t99 = R02["lo_t"]["t_star_linear_interp"]["0.99"]["central"]
n35 = next(r for r in rr if abs(r["tau"] - 0.35) < 1e-9)["A"]["p"]
n40 = next(g for g in grid if abs(g["tau"] - 0.40) < 1e-9)["two_branch"]
t90 = 0.35 + (n35 - 0.9) / (n35 - n40) * 0.05
t50 = C153["A1_conditional_theorem"]["t_star_two_branch"]["0.5"]["central"]
YB = 0.42                                               # bound crossings: dashed drops ending above their labels
for tv_, lev in ((tb99, 0.99), (tb90, 0.9)):
    b.plot([tv_, tv_], [YB, lev], color=BCOL, lw=0.7, ls=(0, (2.5, 1.5)), zorder=1)
    b.plot([0, tv_], [lev, lev], color=st.MUTED, lw=0.5, ls=(0, (3, 2)), zorder=1)
for tv_, lev in ((t99, 0.99), (t90, 0.9), (t50, 0.5)):
    b.plot([tv_, tv_], [-0.02, lev], color=st.AQUA, lw=0.8, zorder=1)
    b.plot([0, tv_], [lev, lev], color=st.AQUA, lw=0.6, ls=(0, (3, 2)), zorder=1)
b.text(t99 - 0.012, 0.03, f"{t99:.3f}", rotation=90, fontsize=7, color=st.INK2, ha="right", va="bottom")
b.text(t90 + 0.012, 0.03, f"{t90:.3f}", rotation=90, fontsize=7, color=st.INK2, ha="left", va="bottom")
b.text(t50 + 0.012, 0.03, f"{t50:.3f}", rotation=90, fontsize=7, color=st.INK2, ha="left", va="bottom")
for tv_ in (tb99, tb90):
    b.text(tv_, YB - 0.015, f"{tv_:.2f}", rotation=90, fontsize=7, color=st.INK2, ha="center", va="top")
xb = 0.86
b.annotate("bound for any\ntime-symmetric state", (xb, float(np.interp(xb, t_cb, B105))), xytext=(0.80, 0.80),
           fontsize=7, color=st.INK2, ha="center", va="bottom", linespacing=1.05,
           arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=1.5))
# never time-symmetric mirror pairs (the |t_x| -> infinity limit), drawn at a separate abscissa
XNR = 1.27
for k, r in enumerate(C153["A2_never_real"]["never_real_pair_NL"]):
    tb = r["two_branch"]
    x = XNR + (k - 0.5) * 0.035
    hs.errbar(b, [x], [tb["p"]], [tb["wilson95"][0]], [tb["wilson95"][1]], ecolor=st.INK, **EB)
    b.plot([x], [tb["p"]], "v", ms=3.6, color=st.INK, zorder=5)
b.text(XNR, 0.17, "never time-symmetric", rotation=90, fontsize=7, color=st.INK2, ha="center", va="bottom")
b.axvline(1.17, color=st.HAIR, lw=0.6, ls=(0, (2, 2)))
b.set_xlim(0.0, 1.33)
b.set_ylim(-0.02, 1.04)
b.set_xticks([0, 0.25, 0.5, 0.75, 1.0, XNR])
b.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", r"$\infty$"])
b.set_xlabel(r"instant of time symmetry $h|t_x|$")
b.set_ylabel(r"two-branch survival $S_2$")
# symbols as in (a) (open circles: 256-512 draws here; line: independent implementation), defined in the caption
st.panel_label(b, "(b)", x=0.03, y=0.13)

# (c) survival region D in the aspect plane -----------------------------------------------------------------------
A = E2["A"]
th_all = np.radians(A["theta_all_deg"])
a_all = np.array(A["a_crit_all"])
fm = {round(float(r["theta_deg_from_plus_d"]), 2): float(r["a_crit"]) for r in FM}
for th, ac in zip(A["theta_all_deg"], a_all):           # the 48 bisected directions are those of A_fatemap.csv
    if round(th, 2) in fm:
        hs.check(f"a_crit({th:.1f})", ac, fm[round(th, 2)], 1e-6)
o = np.argsort(th_all)
th_all, a_all = th_all[o], a_all[o]
xy = np.c_[a_all * np.cos(th_all), a_all * np.sin(th_all)]
area = 0.5 * abs(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
hs.check("area of D (polygon) vs E2", area, A["area_main_linear_refined"], 2e-2)
c.add_patch(Polygon(xy, closed=True, fc=st.AQUA_FILL, ec=st.AQUA, lw=0.9, zorder=2))
SF = 0.104                                              # sigma_floor per aspect mode (paper value)
for deg in (90, 210, 330, 30, 150, 270):                # directions of the extrema (threefold symmetry)
    r_ = float(np.interp(np.radians(deg), th_all, a_all, period=2 * np.pi))
    ls = (0, (1, 1.2)) if deg in (90, 210, 330) else (0, (3, 1.6))
    c.plot([0, r_ * np.cos(np.radians(deg))], [0, r_ * np.sin(np.radians(deg))], color=st.INK2, lw=0.5, ls=ls,
           zorder=3)
for k in (1, 3):
    c.add_patch(Circle((0, 0), k * SF, fill=False, ec=st.INK, lw=0.7, zorder=4))
c.annotate("one cycle shrinks", (0, 0.80), xytext=(0, 1.17), fontsize=7, color=st.INK2, ha="center", va="bottom",
           arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=0.5))
c.text(0.22, -2.42, "one cycle grows", fontsize=7, color=st.INK2, ha="left", va="center")
c.annotate(r"$1\sigma_{\rm floor}$, $3\sigma_{\rm floor}$", (-3 * SF * 0.707, -3 * SF * 0.707), xytext=(-2.28, -1.75),
           fontsize=7, color=st.INK2, ha="left", va="center",
           arrowprops=dict(arrowstyle="-", lw=0.5, color=st.INK2, shrinkA=1, shrinkB=0.5))
c.text(0.62, 0.04, r"$D$", fontsize=8.5, color=st.INK, ha="center", va="center", zorder=5)
c.set_xlim(-2.35, 2.35)
c.set_ylim(-2.75, 1.65)
c.set_aspect("equal", adjustable="box", anchor="S")
c.set_xticks([-2, -1, 0, 1, 2])
c.set_yticks([-2, -1, 0, 1])
c.set_xlabel(r"$\beta_{d,+}$")
c.set_ylabel(r"$\beta_{d2,+}$", labelpad=1)
st.panel_label(c, "(c)", x=0.04, y=0.115)

print(f"s99 band {s99_lo:.3f}-{s99_hi:.3f}, s50 {s50:.2f}, sigma_lin(1) {sig1:.4f}; t99 {t99:.4f} t90 {t90:.4f} "
      f"t50 {t50:.4f}; bound(1.05 D) t99 {tb99:.4f} t90 {tb90:.4f}; area D {area:.3f}; free s=1 {fr[1]:.4f}")
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(st.save(fig, "prd_nonlinear_survival", width=st.DOUBLE, papers=()))
    print(publish("prd_nonlinear_survival"))
